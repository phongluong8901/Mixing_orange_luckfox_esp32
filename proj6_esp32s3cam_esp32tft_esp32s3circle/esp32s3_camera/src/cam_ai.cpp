#include "cam_ai.h"
#include "arpa/inet.h"
#include "esp_camera.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include <atomic>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

static const char *TAG = "CAM_MULTI";

// ================= PINOUT CAMERA ESP32-S3 WROOM CAM =================
#define CAM_PIN_PWDN -1
#define CAM_PIN_RESET -1
#define CAM_PIN_XCLK 15
#define CAM_PIN_SIOD 4
#define CAM_PIN_SIOC 5
#define CAM_PIN_D7 16
#define CAM_PIN_D6 17
#define CAM_PIN_D5 18
#define CAM_PIN_D4 12
#define CAM_PIN_D3 10
#define CAM_PIN_D2 8
#define CAM_PIN_D1 9
#define CAM_PIN_D0 11
#define CAM_PIN_VSYNC 6
#define CAM_PIN_HREF 7
#define CAM_PIN_PCLK 13

// ================= DONG BO BUFFER & TRANG THAI =================
static uint8_t *s_latest_jpg_buf = NULL;
static size_t s_latest_jpg_len = 0;
static SemaphoreHandle_t s_jpg_mutex = NULL;
static SemaphoreHandle_t s_jpg_ready_sem = NULL;
static SemaphoreHandle_t s_status_mutex = NULL;

static std::atomic<int> s_web_clients{0};
static stream_status_t s_status = {};
static int s_vflip = 1;
static int s_hmirror = 0;
static int s_quality = 16;

typedef struct {
  int sock;
  char ip[24];
} tcp_client_t;

static tcp_client_t s_clients[MAX_TCP_CLIENTS];

static void update_client_status_locked(void) {
  int cnt = 0;
  s_status.client_ips[0] = '\0';
  for (int i = 0; i < MAX_TCP_CLIENTS; i++) {
    if (s_clients[i].sock >= 0) {
      if (cnt > 0) {
        strncat(s_status.client_ips, ", ",
                sizeof(s_status.client_ips) - strlen(s_status.client_ips) - 1);
      }
      strncat(s_status.client_ips, s_clients[i].ip,
              sizeof(s_status.client_ips) - strlen(s_status.client_ips) - 1);
      cnt++;
    }
  }
  s_status.client_count = cnt;
  if (cnt == 0) {
    snprintf(s_status.client_ips, sizeof(s_status.client_ips), "--");
  }
}

static void update_latest_jpeg(const uint8_t *src_buf, size_t src_len) {
  if (!src_buf || src_len == 0)
    return;
  uint8_t *copy = (uint8_t *)malloc(src_len);
  if (!copy)
    return;
  memcpy(copy, src_buf, src_len);

  if (xSemaphoreTake(s_jpg_mutex, pdMS_TO_TICKS(15)) == pdTRUE) {
    if (s_latest_jpg_buf)
      free(s_latest_jpg_buf);
    s_latest_jpg_buf = copy;
    s_latest_jpg_len = src_len;
    xSemaphoreGive(s_jpg_mutex);
    xSemaphoreGive(s_jpg_ready_sem);
  } else {
    free(copy);
  }
}

static bool send_all(int sock, const uint8_t *data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    int n = send(sock, data + sent, len - sent, 0);
    if (n < 0) {
      if (errno == EINTR)
        continue;
      ESP_LOGW(TAG, "send() failed at %u/%u bytes, errno=%d", (unsigned)sent,
               (unsigned)len, errno);
      return false;
    }
    if (n == 0)
      return false;
    sent += (size_t)n;
  }
  return true;
}

static bool send_frame_to_client(int sock, uint32_t net_len,
                                 const uint8_t *buf, size_t len) {
  return send_all(sock, (const uint8_t *)&net_len, sizeof(net_len)) &&
         send_all(sock, buf, len);
}

void cam_ai_apply_cmd(char cmd) {
  sensor_t *s = esp_camera_sensor_get();
  if (!s)
    return;
  if (cmd == 'F') {
    s_vflip = !s_vflip;
    s->set_vflip(s, s_vflip);
    ESP_LOGI(TAG, "CMD -> vflip=%d", s_vflip);
  } else if (cmd == 'M') {
    s_hmirror = !s_hmirror;
    s->set_hmirror(s, s_hmirror);
    ESP_LOGI(TAG, "CMD -> hmirror=%d", s_hmirror);
  } else if (cmd == '1') {
    s_quality = 24;
    s->set_quality(s, s_quality);
    ESP_LOGI(TAG, "CMD -> Quality FAST (Q24)");
  } else if (cmd == '2') {
    s_quality = 16;
    s->set_quality(s, s_quality);
    ESP_LOGI(TAG, "CMD -> Quality BAL (Q16)");
  } else if (cmd == '3') {
    s_quality = 10;
    s->set_quality(s, s_quality);
    ESP_LOGI(TAG, "CMD -> Quality HD (Q10)");
  }

  if (xSemaphoreTake(s_status_mutex, pdMS_TO_TICKS(20)) == pdTRUE) {
    s_status.vflip = s_vflip;
    s_status.hmirror = s_hmirror;
    s_status.quality = s_quality;
    xSemaphoreGive(s_status_mutex);
  }
}

static int create_tcp_server(uint16_t port) {
  int srv = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
  if (srv < 0)
    return -1;

  int opt = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  struct sockaddr_in addr = {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_ANY);

  if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
      listen(srv, MAX_TCP_CLIENTS) != 0) {
    close(srv);
    return -1;
  }

  int flags = fcntl(srv, F_GETFL, 0);
  fcntl(srv, F_SETFL, flags | O_NONBLOCK);
  ESP_LOGI(TAG, "Multi-Client TCP Server listening on port %u (max %d screens)",
           (unsigned)port, MAX_TCP_CLIENTS);
  return srv;
}

// ================= TASK PHAT JPEG DONG THOI -> TFT + CIRCLE + WEB =================
static void cam_stream_task(void *arg) {
  ESP_LOGI(TAG, "Multi-Screen APSTA stream task started on Core %d",
           xPortGetCoreID());

  for (int i = 0; i < MAX_TCP_CLIENTS; i++) {
    s_clients[i].sock = -1;
    s_clients[i].ip[0] = '\0';
  }

  int srv_sock = -1;
  int64_t stat_t0_us = esp_timer_get_time();
  uint32_t win_frames = 0;
  uint64_t win_bytes = 0;

  while (true) {
    if (srv_sock < 0) {
      srv_sock = create_tcp_server(CAM_TCP_SERVER_PORT);
      if (srv_sock < 0) {
        vTaskDelay(pdMS_TO_TICKS(500));
        continue;
      }
    }

    // 1. Chap nhan tat ca man hinh moi ket noi (ESP32-TFT & ESP32-S3 Circle)
    while (true) {
      struct sockaddr_in caddr = {};
      socklen_t clen = sizeof(caddr);
      int ns = accept(srv_sock, (struct sockaddr *)&caddr, &clen);
      if (ns < 0)
        break;

      int slot = -1;
      for (int i = 0; i < MAX_TCP_CLIENTS; i++) {
        if (s_clients[i].sock < 0) {
          slot = i;
          break;
        }
      }
      if (slot < 0) {
        close(ns);
        ESP_LOGW(TAG, "Max TCP clients reached, rejected extra connection");
        continue;
      }

      // Dam bao client socket la blocking (tranh ke thua O_NONBLOCK tu srv_sock)
      int cflags = fcntl(ns, F_GETFL, 0);
      if (cflags >= 0) {
        fcntl(ns, F_SETFL, cflags & ~O_NONBLOCK);
      }
      struct timeval tv = {.tv_sec = 4, .tv_usec = 0};
      setsockopt(ns, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
      int flag = 1;
      setsockopt(ns, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));

      char ipbuf[24] = {};
      inet_ntop(AF_INET, &caddr.sin_addr, ipbuf, sizeof(ipbuf));
      s_clients[slot].sock = ns;
      snprintf(s_clients[slot].ip, sizeof(s_clients[slot].ip), "%s", ipbuf);

      if (xSemaphoreTake(s_status_mutex, pdMS_TO_TICKS(15)) == pdTRUE) {
        update_client_status_locked();
        xSemaphoreGive(s_status_mutex);
      }
      ESP_LOGI(TAG, "Screen[%d] connected from %s", slot, ipbuf);
    }

    // Dem so man hinh dang ket noi
    int active_screens = 0;
    for (int i = 0; i < MAX_TCP_CLIENTS; i++) {
      if (s_clients[i].sock >= 0)
        active_screens++;
    }

    if (active_screens == 0 && s_web_clients.load() <= 0) {
      vTaskDelay(pdMS_TO_TICKS(40));
      continue;
    }

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    // 2. Cap nhat cho Web MJPEG :81/stream
    if (s_web_clients.load() > 0) {
      update_latest_jpeg(fb->buf, fb->len);
    }

    // 3. Broadcast JPEG dong thoi toi tat ca man hinh (ESP32-TFT & ESP32-S3 Circle)
    if (active_screens > 0) {
      uint32_t net_len = htonl((uint32_t)fb->len);
      bool changed = false;
      for (int i = 0; i < MAX_TCP_CLIENTS; i++) {
        int sock = s_clients[i].sock;
        if (sock < 0)
          continue;

        if (!send_frame_to_client(sock, net_len, fb->buf, fb->len)) {
          ESP_LOGW(TAG, "Screen[%d] (%s) disconnected", i, s_clients[i].ip);
          close(sock);
          s_clients[i].sock = -1;
          s_clients[i].ip[0] = '\0';
          changed = true;
        } else {
          // Nhan lenh 2 chieu tu ca ESP32-TFT lan ESP32-S3 Circle
          char cmd = 0;
          while (recv(sock, &cmd, 1, MSG_DONTWAIT) == 1) {
            cam_ai_apply_cmd(cmd);
          }
        }
      }
      if (changed &&
          xSemaphoreTake(s_status_mutex, pdMS_TO_TICKS(15)) == pdTRUE) {
        update_client_status_locked();
        s_status.drop_frames++;
        xSemaphoreGive(s_status_mutex);
      }
    }

    // Thong ke FPS & bitrate
    win_frames++;
    win_bytes += fb->len + 4;
    int64_t now = esp_timer_get_time();
    int64_t dt_us = now - stat_t0_us;
    if (dt_us >= 1000000LL) {
      float sec = (float)dt_us / 1000000.0f;
      float fps = (float)win_frames / sec;
      float kbps = ((float)win_bytes / 1024.0f) / sec;
      if (xSemaphoreTake(s_status_mutex, pdMS_TO_TICKS(15)) == pdTRUE) {
        s_status.fps = fps;
        s_status.kbps = kbps;
        s_status.sent_frames += win_frames;
        xSemaphoreGive(s_status_mutex);
      }
      stat_t0_us = now;
      win_frames = 0;
      win_bytes = 0;
    }

    esp_camera_fb_return(fb);
    vTaskDelay(1);
  }
}

// ================= PUBLIC API =================
esp_err_t cam_ai_init(void) {
  camera_config_t config = {};
  config.pin_pwdn = CAM_PIN_PWDN;
  config.pin_reset = CAM_PIN_RESET;
  config.pin_xclk = CAM_PIN_XCLK;
  config.pin_sccb_sda = CAM_PIN_SIOD;
  config.pin_sccb_scl = CAM_PIN_SIOC;
  config.pin_d7 = CAM_PIN_D7;
  config.pin_d6 = CAM_PIN_D6;
  config.pin_d5 = CAM_PIN_D5;
  config.pin_d4 = CAM_PIN_D4;
  config.pin_d3 = CAM_PIN_D3;
  config.pin_d2 = CAM_PIN_D2;
  config.pin_d1 = CAM_PIN_D1;
  config.pin_d0 = CAM_PIN_D0;
  config.pin_vsync = CAM_PIN_VSYNC;
  config.pin_href = CAM_PIN_HREF;
  config.pin_pclk = CAM_PIN_PCLK;

  config.xclk_freq_hz = 20000000;
  config.ledc_timer = LEDC_TIMER_0;
  config.ledc_channel = LEDC_CHANNEL_0;

  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_QVGA; // 320x240 khop 1:1 TFT (320x240) & Circle (240x240 center crop)
  config.jpeg_quality = s_quality;
  config.fb_count = 3;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_LATEST;

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "esp_camera_init failed: 0x%x", err);
    return err;
  }

  sensor_t *s = esp_camera_sensor_get();
  if (s) {
    s->set_vflip(s, s_vflip);
    s->set_hmirror(s, s_hmirror);
    s->set_gain_ctrl(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 1);
    s->set_gainceiling(s, (gainceiling_t)GAINCEILING_16X);
    s->set_ae_level(s, 0);
  }

  s_jpg_mutex = xSemaphoreCreateMutex();
  s_jpg_ready_sem = xSemaphoreCreateBinary();
  s_status_mutex = xSemaphoreCreateMutex();

  snprintf(s_status.client_ips, sizeof(s_status.client_ips), "--");
  s_status.quality = s_quality;
  s_status.vflip = s_vflip;
  s_status.hmirror = s_hmirror;
  return ESP_OK;
}

void cam_ai_start(void) {
  xTaskCreatePinnedToCore(cam_stream_task, "cam_multi", 8192, NULL, 5, NULL, 1);
}

void cam_ai_client_connect(void) { s_web_clients++; }
void cam_ai_client_disconnect(void) {
  if (s_web_clients > 0)
    s_web_clients--;
}

void cam_ai_get_status(stream_status_t *out) {
  if (!out)
    return;
  if (xSemaphoreTake(s_status_mutex, pdMS_TO_TICKS(20)) == pdTRUE) {
    *out = s_status;
    xSemaphoreGive(s_status_mutex);
  }
}

bool cam_ai_get_latest_jpg(uint8_t **out_buf, size_t *out_len,
                           uint32_t timeout_ms) {
  if (xSemaphoreTake(s_jpg_ready_sem, pdMS_TO_TICKS(timeout_ms)) != pdTRUE)
    return false;
  bool ok = false;
  if (xSemaphoreTake(s_jpg_mutex, pdMS_TO_TICKS(25)) == pdTRUE) {
    if (s_latest_jpg_buf && s_latest_jpg_len > 0) {
      uint8_t *copy = (uint8_t *)malloc(s_latest_jpg_len);
      if (copy) {
        memcpy(copy, s_latest_jpg_buf, s_latest_jpg_len);
        *out_buf = copy;
        *out_len = s_latest_jpg_len;
        ok = true;
      }
    }
    xSemaphoreGive(s_jpg_mutex);
  }
  return ok;
}
