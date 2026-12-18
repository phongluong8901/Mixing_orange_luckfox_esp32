#include "web_server.h"
#include "cam_ai.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *TAG = "WEB_SERVER";
static httpd_handle_t s_server = NULL;
static httpd_handle_t s_stream_server = NULL;

static const char *INDEX_HTML =
    "<!DOCTYPE html><html><head><meta charset='utf-8'>"
    "<meta name='viewport' content='width=device-width,initial-scale=1'>"
    "<title>ESP32-S3 Live Cam (Web + TFT)</title>"
    "<style>"
    "*{box-sizing:border-box;}"
    "body{margin:0;background:#0b1120;color:#e2e8f0;font-family:system-ui,-apple-system,sans-serif;display:flex;justify-content:center;padding:14px;}"
    ".wrap{width:100%;max-width:560px;display:flex;flex-direction:column;gap:12px;}"
    ".card{background:#111827;border:1px solid #1f2937;border-radius:14px;padding:14px;}"
    ".hdr{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:10px;}"
    ".title{font-size:14px;font-weight:700;color:#38bdf8;letter-spacing:0.4px;}"
    ".badge{font-size:11px;padding:3px 9px;border-radius:99px;background:#064e3b;color:#34d399;font-weight:700;}"
    ".badge.off{background:#450a0a;color:#f87171;}"
    ".video-box{position:relative;border-radius:10px;overflow:hidden;border:1px solid #334155;background:#020617;aspect-ratio:4/3;}"
    ".video-box img{width:100%;height:100%;object-fit:contain;display:block;}"
    ".grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:10px;}"
    ".stat{background:#0f172a;border:1px solid #1e293b;border-radius:9px;padding:8px;}"
    ".stat .k{font-size:10px;color:#94a3b8;text-transform:uppercase;}"
    ".stat .v{font-size:13px;font-weight:700;color:#f8fafc;margin-top:2px;}"
    ".btns{display:flex;gap:7px;flex-wrap:wrap;margin-top:10px;}"
    "button{flex:1;min-width:78px;background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:9px;padding:9px 8px;font-size:12px;font-weight:700;cursor:pointer;}"
    "button:hover{border-color:#38bdf8;}"
    "button.on{background:#0284c7;border-color:#38bdf8;color:#fff;}"
    ".info{font-size:11px;color:#94a3b8;margin-top:8px;line-height:1.5;}"
    "</style></head><body>"
    "<div class='wrap'>"
    "  <div class='card'>"
    "    <div class='hdr'>"
    "      <span class='title'>ESP32-S3 LIVE CAMERA</span>"
    "      <span id='tft' class='badge off'>WAIT TFT</span>"
    "    </div>"
    "    <div class='video-box'>"
    "      <img id='stream' alt='Live Stream'/>"
    "    </div>"
    "    <div class='btns'>"
    "      <button onclick=\"sendCmd('F')\">FLIP</button>"
    "      <button onclick=\"sendCmd('M')\">MIRROR</button>"
    "      <button id='q24' onclick=\"sendCmd('1')\">FAST</button>"
    "      <button id='q16' onclick=\"sendCmd('2')\">BAL</button>"
    "      <button id='q10' onclick=\"sendCmd('3')\">HD</button>"
    "    </div>"
    "  </div>"
    "  <div class='card'>"
    "    <div class='hdr' style='margin-bottom:4px;'>"
    "      <span class='title'>TRANG THAI HE THONG</span>"
    "      <span style='font-size:11px;color:#94a3b8;' id='tft-ip'>TFT: --</span>"
    "    </div>"
    "    <div class='grid'>"
    "      <div class='stat'><div class='k'>Cam FPS</div><div class='v' id='s-fps'>0.0</div></div>"
    "      <div class='stat'><div class='k'>Bitrate</div><div class='v' id='s-kbps'>0 KB/s</div></div>"
    "      <div class='stat'><div class='k'>Frames</div><div class='v' id='s-sent'>0</div></div>"
    "      <div class='stat'><div class='k'>Gosu RSSI</div><div class='v' id='s-rssi'>-- dBm</div></div>"
    "      <div class='stat'><div class='k'>Free PSRAM</div><div class='v' id='s-psram'>-- KB</div></div>"
    "      <div class='stat'><div class='k'>Uptime</div><div class='v' id='s-up'>0s</div></div>"
    "    </div>"
    "    <div class='info'>AP cho ESP32-TFT: <b>ESP32S3-CAM</b> (Pass: 12345678, TCP 192.168.4.1:9001)</div>"
    "  </div>"
    "</div>"
    "<script>"
    "const img=document.getElementById('stream');"
    "function startStream(){img.src=`http://${location.hostname}:81/stream?t=${Date.now()}`;}"
    "img.onerror=()=>setTimeout(startStream,1500);"
    "startStream();"
    "function fmtUp(s){const m=Math.floor(s/60);return m>0?`${m}m ${s%60}s`:`${s}s`;}"
    "async function sendCmd(c){await fetch('/cmd?c='+c).catch(()=>{});}"
    "let busy=false;"
    "setInterval(async()=>{"
    "  if(busy)return;busy=true;"
    "  try{"
    "    const r=await (await fetch('/status')).json();"
    "    const tft=document.getElementById('tft');"
    "    if(r.tft_connected){tft.textContent='TFT LINKED';tft.className='badge';}"
    "    else{tft.textContent='WAIT TFT';tft.className='badge off';}"
    "    document.getElementById('tft-ip').textContent='TFT: '+r.tft_ip;"
    "    document.getElementById('s-fps').textContent=r.fps.toFixed(1);"
    "    document.getElementById('s-kbps').textContent=r.kbps.toFixed(1)+' KB/s';"
    "    document.getElementById('s-sent').textContent=r.sent;"
    "    document.getElementById('s-rssi').textContent=r.rssi+' dBm';"
    "    document.getElementById('s-psram').textContent=r.psram_kb+' KB';"
    "    document.getElementById('s-up').textContent=fmtUp(r.uptime);"
    "    ['q24','q16','q10'].forEach(id=>document.getElementById(id).className='');"
    "    const qEl=document.getElementById('q'+r.quality);if(qEl)qEl.className='on';"
    "  }catch(e){}finally{busy=false;}"
    "},1000);"
    "</script></body></html>";

static esp_err_t root_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, INDEX_HTML, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t cmd_handler(httpd_req_t *req) {
  char query[32] = {};
  char c_str[8] = {};
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) == ESP_OK &&
      httpd_query_key_value(query, "c", c_str, sizeof(c_str)) == ESP_OK &&
      c_str[0] != '\0') {
    cam_ai_apply_cmd(c_str[0]);
  }
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_sendstr(req, "{\"ok\":true}");
}

static esp_err_t status_handler(httpd_req_t *req) {
  stream_status_t st = {};
  cam_ai_get_status(&st);

  int rssi = 0;
  wifi_ap_record_t ap_info;
  if (esp_wifi_sta_get_ap_info(&ap_info) == ESP_OK) {
    rssi = ap_info.rssi;
  }
  uint32_t psram_kb = heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024;
  uint32_t uptime = (uint32_t)(esp_timer_get_time() / 1000000ULL);

  char buf[384];
  snprintf(buf, sizeof(buf),
           "{\"tft_connected\":%s,\"tft_ip\":\"%s\",\"fps\":%.1f,"
           "\"kbps\":%.1f,\"sent\":%lu,\"quality\":%d,\"vflip\":%d,"
           "\"hmirror\":%d,\"rssi\":%d,\"psram_kb\":%lu,\"uptime\":%lu}",
           st.tft_connected ? "true" : "false", st.tft_ip, st.fps, st.kbps,
           (unsigned long)st.sent_frames, st.quality, st.vflip, st.hmirror,
           rssi, (unsigned long)psram_kb, (unsigned long)uptime);

  httpd_resp_set_type(req, "application/json");
  return httpd_resp_send(req, buf, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t stream_handler(httpd_req_t *req) {
  cam_ai_client_connect();
  esp_err_t res =
      httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=frame");
  if (res != ESP_OK) {
    cam_ai_client_disconnect();
    return res;
  }

  static const char *STREAM_BOUNDARY = "\r\n--frame\r\n";
  static const char *STREAM_PART =
      "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";
  char part_buf[128];

  while (true) {
    uint8_t *send_buf = NULL;
    size_t send_len = 0;
    if (!cam_ai_get_latest_jpg(&send_buf, &send_len, 400))
      continue;

    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
    if (res == ESP_OK) {
      size_t hlen =
          snprintf(part_buf, sizeof(part_buf), STREAM_PART, (unsigned)send_len);
      res = httpd_resp_send_chunk(req, part_buf, hlen);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char *)send_buf, send_len);
    }
    free(send_buf);
    if (res != ESP_OK)
      break;
  }

  cam_ai_client_disconnect();
  return res;
}

void web_server_start(void) {
  if (s_server == NULL) {
    httpd_config_t config = HTTPD_DEFAULT_CONFIG();
    config.server_port = 80;
    config.ctrl_port = 32768;
    config.core_id = 0;
    if (httpd_start(&s_server, &config) == ESP_OK) {
      httpd_uri_t uris[] = {
          {.uri = "/", .method = HTTP_GET, .handler = root_handler, .user_ctx = NULL},
          {.uri = "/status", .method = HTTP_GET, .handler = status_handler, .user_ctx = NULL},
          {.uri = "/cmd", .method = HTTP_GET, .handler = cmd_handler, .user_ctx = NULL},
      };
      for (auto &u : uris)
        httpd_register_uri_handler(s_server, &u);
      ESP_LOGI(TAG, "Web Server started on port 80!");
    }
  }

  if (s_stream_server == NULL) {
    httpd_config_t stream_cfg = HTTPD_DEFAULT_CONFIG();
    stream_cfg.server_port = 81;
    stream_cfg.ctrl_port = 32769;
    stream_cfg.core_id = 0;
    if (httpd_start(&s_stream_server, &stream_cfg) == ESP_OK) {
      httpd_uri_t stream_uri = {.uri = "/stream",
                                .method = HTTP_GET,
                                .handler = stream_handler,
                                .user_ctx = NULL};
      httpd_register_uri_handler(s_stream_server, &stream_uri);
      ESP_LOGI(TAG, "Live Stream Server started on port 81!");
    }
  }
}
