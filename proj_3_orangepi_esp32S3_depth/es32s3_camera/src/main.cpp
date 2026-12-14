#include "cam_ai.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_psram.h"
#include "esp_wifi.h"
#include "nvs_flash.h"
#include "web_server.h"
#include <string.h>

static const char *TAG = "MAIN";

#define WIFI_SSID "Gosu"
#define WIFI_PASS "123456789"

static void wifi_event_handler(void *arg, esp_event_base_t event_base,
                               int32_t event_id, void *event_data) {
  if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
    esp_wifi_connect();
  } else if (event_base == WIFI_EVENT &&
             event_id == WIFI_EVENT_STA_DISCONNECTED) {
    ESP_LOGW(TAG, "WiFi disconnected, reconnecting...");
    cam_ai_notify_wifi(false);
    esp_wifi_connect();
  } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
    ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
    ESP_LOGI(TAG, "==========================================");
    ESP_LOGI(TAG, "ESP32 Web UI : http://" IPSTR "/", IP2STR(&event->ip_info.ip));
    ESP_LOGI(TAG, "Debug Stream : http://" IPSTR ":81/stream",
             IP2STR(&event->ip_info.ip));
    ESP_LOGI(TAG, "==========================================");
    cam_ai_notify_wifi(true);
    web_server_start();
  }
}

static void init_wifi(void) {
  ESP_ERROR_CHECK(esp_netif_init());
  ESP_ERROR_CHECK(esp_event_loop_create_default());
  esp_netif_create_default_wifi_sta();

  wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
  ESP_ERROR_CHECK(esp_wifi_init(&cfg));

  ESP_ERROR_CHECK(esp_event_handler_instance_register(
      WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL));
  ESP_ERROR_CHECK(esp_event_handler_instance_register(
      IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL));

  wifi_config_t wifi_config = {};
  strcpy((char *)wifi_config.sta.ssid, WIFI_SSID);
  strcpy((char *)wifi_config.sta.password, WIFI_PASS);

  ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
  ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wifi_config));
  ESP_ERROR_CHECK(esp_wifi_start());
  // Tắt chế độ tiết kiệm điện Wi-Fi để giảm độ trễ TCP và đẩy FPS stream lên cao
  ESP_ERROR_CHECK(esp_wifi_set_ps(WIFI_PS_NONE));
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

  cam_ai_start();
  init_wifi();
}