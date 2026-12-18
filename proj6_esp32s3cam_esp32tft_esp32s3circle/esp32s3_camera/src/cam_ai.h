#pragma once

#include "esp_err.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define CAM_TCP_SERVER_PORT 9001
#define MAX_TCP_CLIENTS 3

typedef struct {
  float fps;
  float kbps;
  uint32_t sent_frames;
  uint32_t drop_frames;
  int client_count;
  char client_ips[96];
  int quality;
  int vflip;
  int hmirror;
} stream_status_t;

esp_err_t cam_ai_init(void);
void cam_ai_start(void);

void cam_ai_client_connect(void);
void cam_ai_client_disconnect(void);
bool cam_ai_get_latest_jpg(uint8_t **out_buf, size_t *out_len,
                           uint32_t timeout_ms);

void cam_ai_get_status(stream_status_t *out);
void cam_ai_apply_cmd(char cmd);
