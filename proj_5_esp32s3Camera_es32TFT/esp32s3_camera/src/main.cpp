#include "cam_ai.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_psram.h"
#include "esp_wifi.h"
#include "nvs_flash.h"
#include "web_server.h"
#include <string.h>

static const char *TAG = "MAIN";

// STA: Ket noi Wi-Fi nha de mo Web xem online tren PC / Dien thoai / iPad
#define STA_WIFI_SSID "Gosu"
#define STA_WIFI_PASS "123456789"

// AP: Phat Wi-Fi truc tiep rieng cho man hinh ESP32-TFT (IP co dinh 192.168.4.1)
#define AP_WIFI_SSID "ESP32S3-CAM"
#define AP_WIFI_PASS "12345678"

static void wifi_event_handler(void *arg, esp_event_base_t event_base,
                               int32_t event_id, void *event_data) {
  if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
    esp_wifi_connect();
  } else if (event_base == WIFI_EVENT &&
             event_id == WIFI_EVENT_STA_DISCONNECTED) {
    ESP_LOGW(TAG, "STA WiFi disconnected, reconnecting to %s...", STA_WIFI_SSID);
    esp_wifi_connect();
  } else if (event_base == WIFI_EVENT &&
             event_id == WIFI_EVENT_AP_STACONNECTED) {
    wifi_event_ap_staconnected_t *ev =
        (wifi_event_ap_staconnected_t *)event_data;
    ESP_LOGI(TAG, "ESP32-TFT/Client joined AP (MAC " MACSTR ")",
             MAC2STR(ev->mac));
  } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
    ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
    ESP_LOGI(TAG, "==========================================");
    ESP_LOGI(TAG, "Web UI (Gosu): http://" IPSTR "/",
             IP2STR(&event->ip_info.ip));
    ESP_LOGI(TAG, "MJPEG Stream : http://" IPSTR ":81/stream",
             IP2STR(&event->ip_info.ip));
    ESP_LOGI(TAG, "AP for TFT   : %s / %s (192.168.4.1:9001)", AP_WIFI_SSID,
             AP_WIFI_PASS);
    ESP_LOGI(TAG, "==========================================");
  }
}

static void init_wifi_apsta(void) {
  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());
  esp_netif_create_default_wifi_sta();
  esp_netif_create_default_wifi_ap();

  wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&cfg));

  ESP_ERROR_CHECK(esp_event_handler_instance_register(
      WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
  ESP_ERROR_CHECK(esp_event_handler_instance_register(
      IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));

  wifi_config_t sta_cfg = {};
  strcpy((char *)sta_cfg.sta.ssid, STA_WIFI_SSID);
  strcpy((char *)sta_cfg.sta.password, STA_WIFI_PASS);

  wifi_config_t ap_cfg = {};
  strcpy((char *)ap_cfg.ap.ssid, AP_WIFI_SSID);
  ap_cfg.ap.ssid_len = strlen(AP_WIFI_SSID);
  strcpy((char *)ap_cfg.ap.password, AP_WIFI_PASS);
  ap_cfg.ap.max_connection = 4;
  ap_cfg.ap.authmode = WIFI_AUTH_WPA2_PSK;
  ap_cfg.ap.channel = 1;

  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_APSTA));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &sta_cfg));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &ap_cfg));
  ESP_ERROR_CHECK(esp_wifi_start());
  // Tat tiet kiem dien Wi-Fi de giam do tre TCP va tang FPS cho ca Web & TFT
  ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));

  ESP_LOGI(TAG, "Wi-Fi APSTA started | AP=%s (192.168.4.1) | STA=%s",
           AP_WIFI_SSID, STA_WIFI_SSID);
}

extern "C" void app_main(void) {
  esp_err_t ret = nvs_flash_init();
  if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
      ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
    ESP_ERROR_CHECK(nvs_flash_erase());
    ret = nvs_flash_init();
  }
  ESP_ERROR_CHECK(ret);

  ESP_LOGI(TAG, "PSRAM size: %zu bytes", esp_psram_get_size());

  if (cam_ai_init() != ESP_OK) {
    ESP_LOGE(TAG, "Camera init failed, halt");
    return;
  }

  init_wifi_apsta();
  web_server_start();
  cam_ai_start();
}
