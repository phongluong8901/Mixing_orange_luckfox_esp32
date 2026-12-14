#pragma once

#include "esp_err.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Mặc định trùng với IP Orange Pi 6 (Wi-Fi Gosu) & port TCP trong orangepi6_os/config.py
#define DEFAULT_OPI6_IP "192.168.1.11"
#define DEFAULT_OPI6_PORT 9001

typedef struct {
  float fps;
  float kbps;
  uint32_t sent_frames;
  uint32_t drop_frames;
  bool connected;
  char target_ip[64];
  uint16_t target_port;
} stream_status_t;

esp_err_t cam_ai_init(void);
void cam_ai_start(void);
void cam_ai_notify_wifi(bool connected);

void cam_ai_client_connect(void);
void cam_ai_client_disconnect(void);
bool cam_ai_get_latest_jpg(uint8_t **out_buf, size_t *out_len,
                           uint32_t timeout_ms);

void cam_ai_get_status(stream_status_t *out);
esp_err_t cam_ai_set_target(const char *ip, uint16_t port);
