#include "cam_ai.h"
#include "arpa/inet.h"
#include "esp_camera.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include "nvs.h"
#include <atomic>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

static const char *TAG = "CAM_OPI6";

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

// NVS keys để lưu IP/Port của Orange Pi 6 (đổi được qua Web UI không cần nạp lại)
#define NVS_NAMESPACE "opi6_cfg"
#define NVS_KEY_IP "ip"
#define NVS_KEY_PORT "port"

// ================= ĐỒNG BỘ BUFFER & TRẠNG THÁI =================
static uint8_t *s_latest_jpg_buf = NULL;
static size_t s_latest_jpg_len = 0;
static SemaphoreHandle_t s_jpg_mutex = NULL;
static SemaphoreHandle_t s_jpg_ready_sem = NULL;
static SemaphoreHandle_t s_status_mutex = NULL;

static std::atomic<int> s_client_count{0};
static std::atomic<bool> s_wifi_up{false};
static std::atomic<bool> s_reconnect_req{false};

static stream_status_t s_status = {};

static void load_target_from_nvs(void) {
  strncpy(s_status.target_ip, DEFAULT_OPI6_IP,
          sizeof(s_status.target_ip) - 1);
  s_status.target_port = DEFAULT_OPI6_PORT;

  nvs_handle_t h;
  if (nvs_open(NVS_NAMESPACE, NVS_READONLY, &h) == ESP_OK) {
    size_t len = sizeof(s_status.target_ip);
    if (nvs_get_str(h, NVS_KEY_IP, s_status.target_ip, &len) != ESP_OK ||
        s_status.target_ip[0] == '\0') {
      strncpy(s_status.target_ip, DEFAULT_OPI6_IP,
              sizeof(s_status.target_ip) - 1);
    }
    uint16_t port = DEFAULT_OPI6_PORT;
    if (nvs_get_u16(h, NVS_KEY_PORT, &port) == ESP_OK && port > 0) {
      s_status.target_port = port;
    }
    nvs_close(h);
  }
  ESP_LOGI(TAG, "Orange Pi 6 target: %s:%u", s_status.target_ip,
           (unsigned)s_status.target_port);
}

static void update_latest_jpeg(const uint8_t *src_buf, size_t src_len) {
  if (!src_buf || src_len == 0)
    return;
  uint8_t *copy = (uint8_t *)malloc(src_len);
  if (!copy)
    return;
  memcpy(copy, src_buf, src_len);

  if (xSemaphoreTake(s_jpg_mutex, pdMS_TO_TICKS(20)) == pdTRUE) {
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
    if (n <= 0) {
      return false;
    }
    sent += (size_t)n;
  }
  return true;
}

static int connect_opi6(const char *ip, uint16_t port) {
  struct sockaddr_in dest = {};
  dest.sin_family = AF_INET;
  dest.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &dest.sin_addr) != 1) {
    ESP_LOGE(TAG, "Invalid Orange Pi 6 IP: %s", ip);
    return -1;
  }

  int sock = socket(AF_INET, SOCK_STREAM, IPPROTO_IP);
  if (sock < 0) {
    ESP_LOGE(TAG, "socket() failed: errno %d", errno);
    return -1;
  }

  // Timeout gửi/nhận (4s để tránh ngắt oan khi Wi-Fi hơi giật)
  struct timeval tv = {};
  tv.tv_sec = 4;
  tv.tv_usec = 0;
  setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

  int sndbuf = 32768;
  setsockopt(sock, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));

  int flag = 1;
  setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &flag, sizeof(flag));

  if (connect(sock, (struct sockaddr *)&dest, sizeof(dest)) != 0) {
    close(sock);
    return -1;
  }

  ESP_LOGI(TAG, "Connected to Orange Pi 6 NPU at %s:%u", ip, (unsigned)port);
  return sock;
}

// ================= TASK STREAM HARDWARE JPEG -> ORANGE PI 6 =================
// Giao thức khớp 100% với orangepi6_os/core/camera.py (ESP32TCPCamera):
//   [4-byte uint32 big-endian length][JPEG bytes]
static void cam_stream_task(void *arg) {
  ESP_LOGI(TAG, "Camera -> Orange Pi 6 TCP stream task started on Core %d",
           xPortGetCoreID());

  int sock = -1;
  int64_t last_conn_try_us = 0;
  int64_t stat_t0_us = esp_timer_get_time();
  uint32_t win_frames = 0;
  uint64_t win_bytes = 0;

  while (true) {
    // Đọc cấu hình target hiện tại
    char ip[64];
    uint16_t port = DEFAULT_OPI6_PORT;
    if (xSemaphoreTake(s_status_mutex, pdMS_TO_TICKS(10)) == pdTRUE) {
      strncpy(ip, s_status.target_ip, sizeof(ip) - 1);
      ip[sizeof(ip) - 1] = '\0';
      port = s_status.target_port;
      xSemaphoreGive(s_status_mutex);
    }

    // Nếu người dùng đổi IP hoặc Wi-Fi rớt -> đóng socket cũ
    if (s_reconnect_req.exchange(false) || !s_wifi_up.load()) {
      if (sock >= 0) {
        close(sock);
        sock = -1;
      }
      if (xSemaphoreTake(s_status_mutex, pdMS_TO_TICKS(10)) == pdTRUE) {
        s_status.connected = false;
        s_status.fps = 0.0f;
        s_status.kbps = 0.0f;
        xSemaphoreGive(s_status_mutex);
      }
    }

    // Tự động kết nối lại Orange Pi 6 mỗi 1.5s khi đã có Wi-Fi
    if (sock < 0 && s_wifi_up.load()) {
      int64_t now = esp_timer_get_time();
      if (now - last_conn_try_us >= 1500000LL) {
        last_conn_try_us = now;
        sock = connect_opi6(ip, port);
        if (sock >= 0) {
          stat_t0_us = esp_timer_get_time();
          win_frames = 0;
          win_bytes = 0;
          if (xSemaphoreTake(s_status_mutex, pdMS_TO_TICKS(10)) == pdTRUE) {
            s_status.connected = true;
            xSemaphoreGive(s_status_mutex);
          }
        }
      }
    }

    // Chỉ lấy frame khi đã kết nối Luckfox hoặc có trình duyệt xem preview :81
    if (sock < 0 && s_client_count.load() <= 0) {
      vTaskDelay(pdMS_TO_TICKS(50));
      continue;
    }

    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    // Gửi cho trình duyệt preview :81/stream nếu có người đang mở
    if (s_client_count.load() > 0) {
      update_latest_jpeg(fb->buf, fb->len);
    }

    // Gửi thẳng hardware JPEG sang Luckfox TCP :9001 (gộp header+JPEG giảm gói TCP)
    if (sock >= 0) {
      uint32_t net_len = htonl((uint32_t)fb->len);
      struct iovec iov[2] = {
          {.iov_base = &net_len, .iov_len = sizeof(net_len)},
          {.iov_base = fb->buf, .iov_len = fb->len},
      };
      struct msghdr msg = {};
      msg.msg_iov = iov;
      msg.msg_iovlen = 2;
      size_t total = sizeof(net_len) + fb->len;
      ssize_t w = sendmsg(sock, &msg, 0);
      bool ok = (w == (ssize_t)total);
      if (!ok && w > 0) {
        // Trường hợp gửi một phần -> gửi tiếp phần còn lại
        size_t sent = (size_t)w;
        if (sent < sizeof(net_len)) {
          ok = send_all(sock, ((const uint8_t *)&net_len) + sent,
                        sizeof(net_len) - sent) &&
               send_all(sock, fb->buf, fb->len);
        } else {
          size_t off = sent - sizeof(net_len);
          ok = send_all(sock, fb->buf + off, fb->len - off);
        }
      }

      if (!ok) {
        ESP_LOGW(TAG, "Lost connection to Orange Pi 6 (%s:%u), reconnecting...",
                 ip, (unsigned)port);
        close(sock);
        sock = -1;
        if (xSemaphoreTake(s_status_mutex, pdMS_TO_TICKS(10)) == pdTRUE) {
          s_status.connected = false;
          s_status.drop_frames++;
          s_status.fps = 0.0f;
          s_status.kbps = 0.0f;
          xSemaphoreGive(s_status_mutex);
        }
      } else {
        win_frames++;
        win_bytes += fb->len + 4;
        int64_t now = esp_timer_get_time();
        int64_t dt_us = now - stat_t0_us;
        if (dt_us >= 1000000LL) {
          float sec = (float)dt_us / 1000000.0f;
          float fps = (float)win_frames / sec;
          float kbps = ((float)win_bytes / 1024.0f) / sec;
          if (xSemaphoreTake(s_status_mutex, pdMS_TO_TICKS(10)) == pdTRUE) {
            s_status.fps = fps;
            s_status.kbps = kbps;
            s_status.sent_frames += win_frames;
            xSemaphoreGive(s_status_mutex);
          }
          ESP_LOGI(TAG, "Stream -> %s:%u | %.1f FPS | %.1f KB/s | frame=%u B",
                   ip, (unsigned)port, fps, kbps, (unsigned)fb->len);
          stat_t0_us = now;
          win_frames = 0;
          win_bytes = 0;
        }
      }
    }

    esp_camera_fb_return(fb);
    // Nhường CPU 1 tick cho Wi-Fi stack (giữ ~20-30 FPS mượt, không starve WDT)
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

  // Dùng Hardware JPEG trực tiếp từ cảm biến OV3660/OV2640/OV5640
  // QVGA (320x240) lớn hơn input MiDaS v2 (256x256) và giữ 20-30 FPS ổn định cả khi thiếu sáng
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_QVGA;
  config.jpeg_quality = 16; // 14-18: ảnh nét, ~6-12KB/frame, Wi-Fi cực mượt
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
    s->set_vflip(s, 1);
    s->set_hmirror(s, 0);
    // Tăng giới hạn ISO & bật AEC DSP để cảm biến không tụt xuống 1-2 FPS khi phòng thiếu sáng
    s->set_gain_ctrl(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 1);
    s->set_gainceiling(s, (gainceiling_t)GAINCEILING_16X);
    s->set_ae_level(s, 0);
  }

  s_jpg_mutex = xSemaphoreCreateMutex();
  s_jpg_ready_sem = xSemaphoreCreateBinary();
  s_status_mutex = xSemaphoreCreateMutex();

  load_target_from_nvs();
  return ESP_OK;
}

void cam_ai_start(void) {
  xTaskCreatePinnedToCore(cam_stream_task, "cam_opi6", 8192, NULL, 5, NULL, 1);
}

void cam_ai_notify_wifi(bool connected) {
  s_wifi_up.store(connected);
  if (!connected) {
    s_reconnect_req.store(true);
  }
}

void cam_ai_client_connect(void) { s_client_count++; }
void cam_ai_client_disconnect(void) {
  if (s_client_count > 0)
    s_client_count--;
}

void cam_ai_get_status(stream_status_t *out) {
  if (!out)
    return;
  if (xSemaphoreTake(s_status_mutex, pdMS_TO_TICKS(20)) == pdTRUE) {
    *out = s_status;
    xSemaphoreGive(s_status_mutex);
  }
}

esp_err_t cam_ai_set_target(const char *ip, uint16_t port) {
  if (!ip || ip[0] == '\0' || port == 0)
    return ESP_ERR_INVALID_ARG;

  struct in_addr tmp;
  if (inet_pton(AF_INET, ip, &tmp) != 1)
    return ESP_ERR_INVALID_ARG;

  if (xSemaphoreTake(s_status_mutex, pdMS_TO_TICKS(50)) == pdTRUE) {
    strncpy(s_status.target_ip, ip, sizeof(s_status.target_ip) - 1);
    s_status.target_ip[sizeof(s_status.target_ip) - 1] = '\0';
    s_status.target_port = port;
    xSemaphoreGive(s_status_mutex);
  }

  nvs_handle_t h;
  if (nvs_open(NVS_NAMESPACE, NVS_READWRITE, &h) == ESP_OK) {
    nvs_set_str(h, NVS_KEY_IP, ip);
    nvs_set_u16(h, NVS_KEY_PORT, port);
    nvs_commit(h);
    nvs_close(h);
  }

  s_reconnect_req.store(true);
  ESP_LOGI(TAG, "Updated Orange Pi 6 target -> %s:%u", ip, (unsigned)port);
  return ESP_OK;
}

bool cam_ai_get_latest_jpg(uint8_t **out_buf, size_t *out_len,
                           uint32_t timeout_ms) {
  if (xSemaphoreTake(s_jpg_ready_sem, pdMS_TO_TICKS(timeout_ms)) != pdTRUE)
    return false;
  bool ok = false;
  if (xSemaphoreTake(s_jpg_mutex, pdMS_TO_TICKS(30)) == pdTRUE) {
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
