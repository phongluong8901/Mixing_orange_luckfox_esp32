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
    "<title>ESP32-S3 -> Orange Pi 6 NPU Cam</title>"
    "<style>"
    "*{box-sizing:border-box;}"
    "body{margin:0;background:#0b1120;color:#e2e8f0;font-family:ui-monospace,"
    "SFMono-Regular,Menlo,monospace;display:flex;justify-content:center;"
    "padding:16px;}"
    ".wrap{width:100%;max-width:460px;display:flex;flex-direction:column;gap:"
    "12px;}"
    ".card{background:#111827;border:1px solid #1f2937;border-radius:12px;"
    "padding:14px;}"
    ".hdr{display:flex;justify-content:space-between;align-items:center;"
    "margin-bottom:10px;}"
    ".title{font-size:14px;font-weight:700;color:#38bdf8;letter-spacing:0.6px;}"
    ".badge{font-size:11px;padding:3px 8px;border-radius:99px;background:"
    "#064e3b;color:#34d399;font-weight:700;}"
    ".badge.off{background:#450a0a;color:#f87171;}"
    ".grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;}"
    ".stat{background:#0f172a;border:1px solid #1e293b;border-radius:8px;"
    "padding:8px;}"
    ".stat .k{font-size:10px;color:#94a3b8;text-transform:uppercase;}"
    ".stat .v{font-size:13px;font-weight:700;color:#f8fafc;margin-top:2px;}"
    ".row{display:flex;gap:8px;margin-top:8px;}"
    "input{background:#0f172a;border:1px solid #334155;color:#f8fafc;"
    "border-radius:8px;padding:8px;font-family:inherit;font-size:13px;}"
    "input#ip{flex:1;}"
    "input#port{width:84px;}"
    "button,a.btn{background:#0284c7;color:#fff;border:none;border-radius:8px;"
    "padding:8px 12px;font-family:inherit;font-size:12px;font-weight:700;"
    "cursor:pointer;text-decoration:none;display:inline-flex;align-items:center;"
    "justify-content:center;}"
    "button.sec{background:#1e293b;color:#cbd5e1;border:1px solid #334155;}"
    "img{width:100%;border-radius:8px;border:1px solid #334155;display:none;"
    "margin-top:10px;background:#020617;aspect-ratio:4/3;object-fit:contain;}"
    ".msg{font-size:11px;color:#94a3b8;margin-top:6px;min-height:14px;}"
    "</style></head><body>"
    "<div class='wrap'>"
    "  <div class='card'>"
    "    <div class='hdr'>"
    "      <span class='title'>ESP32-S3 -> ORANGE PI 6 NPU</span>"
    "      <span id='conn' class='badge off'>WAIT OPI6</span>"
    "    </div>"
    "    <div class='grid'>"
    "      <div class='stat'><div class='k'>Stream FPS</div><div class='v' "
    "id='s-fps'>0.0</div></div>"
    "      <div class='stat'><div class='k'>Bitrate</div><div class='v' "
    "id='s-kbps'>0 KB/s</div></div>"
    "      <div class='stat'><div class='k'>Sent</div><div class='v' "
    "id='s-sent'>0</div></div>"
    "      <div class='stat'><div class='k'>Wi-Fi RSSI</div><div class='v' "
    "id='s-rssi'>-- dBm</div></div>"
    "      <div class='stat'><div class='k'>Free PSRAM</div><div class='v' "
    "id='s-psram'>-- KB</div></div>"
    "      <div class='stat'><div class='k'>Uptime</div><div class='v' "
    "id='s-up'>0s</div></div>"
    "    </div>"
    "  </div>"
    "  <div class='card'>"
    "    <div class='hdr' style='margin-bottom:4px;'>"
    "      <span class='title'>ORANGE PI 6 TARGET (TCP)</span>"
    "      <a id='npu-ui' class='btn' target='_blank' href='#'>Mở NPU Web UI</a>"
    "    </div>"
    "    <div class='row'>"
    "      <input id='ip' placeholder='192.168.1.11'/>"
    "      <input id='port' type='number' placeholder='9001'/>"
    "      <button onclick='saveTarget()'>Lưu</button>"
    "    </div>"
    "    <div class='msg' id='msg'></div>"
    "  </div>"
    "  <div class='card'>"
    "    <div class='hdr' style='margin-bottom:0;'>"
    "      <span class='title'>LOCAL DEBUG PREVIEW</span>"
    "      <button class='sec' id='btn-prev' onclick='togglePrev()'>Bật Preview</button>"
    "    </div>"
    "    <img id='stream' alt='Preview'/>"
    "  </div>"
    "</div>"
    "<script>"
    "let inited=false,prevOn=false,busy=false;"
    "function fmtUp(s){const m=Math.floor(s/60);return m>0?`${m}m ${s%60}s`:`${s}s`;}"
    "function togglePrev(){"
    "  prevOn=!prevOn;"
    "  const img=document.getElementById('stream');"
    "  const btn=document.getElementById('btn-prev');"
    "  if(prevOn){img.src=`http://${location.hostname}:81/stream`;img.style.display='block';btn.textContent='Tắt Preview';}"
    "  else{img.src='';img.style.display='none';btn.textContent='Bật Preview';}"
    "}"
    "async function saveTarget(){"
    "  const ip=document.getElementById('ip').value.trim();"
    "  const port=document.getElementById('port').value.trim();"
    "  const msg=document.getElementById('msg');"
    "  try{"
    "    const r=await fetch(`/set_target?ip=${encodeURIComponent(ip)}&port=${encodeURIComponent(port)}`);"
    "    msg.textContent=r.ok?'Đã lưu & đang kết nối lại Orange Pi 6...':'IP hoặc Port không hợp lệ!';"
    "  }catch(e){msg.textContent='Lỗi kết nối ESP32';}"
    "}"
    "setInterval(async()=>{"
    "  if(busy)return;busy=true;"
    "  const conn=document.getElementById('conn');"
    "  try{"
    "    const r=await (await fetch('/status')).json();"
    "    if(r.connected){conn.textContent='OPI6 LINKED';conn.className='badge';}"
    "    else{conn.textContent='WAIT OPI6';conn.className='badge off';}"
    "    document.getElementById('s-fps').textContent=r.fps.toFixed(1);"
    "    document.getElementById('s-kbps').textContent=r.kbps.toFixed(1)+' KB/s';"
    "    document.getElementById('s-sent').textContent=r.sent;"
    "    document.getElementById('s-rssi').textContent=r.rssi+' dBm';"
    "    document.getElementById('s-psram').textContent=r.psram_kb+' KB';"
    "    document.getElementById('s-up').textContent=fmtUp(r.uptime);"
    "    document.getElementById('npu-ui').href=`http://${r.target_ip}:8000/`;"
    "    if(!inited){document.getElementById('ip').value=r.target_ip;document.getElementById('port').value=r.target_port;inited=true;}"
    "  }catch(e){conn.textContent='OFFLINE';conn.className='badge off';}"
    "  finally{busy=false;}"
    "},1000);"
    "</script></body></html>";

static esp_err_t root_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, INDEX_HTML, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t status_handler(httpd_req_t *req) {
  stream_status_t st = {};
  cam_ai_get_status(&st);

  int rssi = 0;
  wifi_ap_record_t ap_info;
  if (esp_wifi_sta_get_ap_info(&ap_info) == ESP_OK) {
    rssi = ap_info.rssi;
  }
  uint32_t ram_kb = heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024;
  uint32_t psram_kb = heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1024;
  uint32_t uptime = (uint32_t)(esp_timer_get_time() / 1000000ULL);

  char buf[512];
  snprintf(buf, sizeof(buf),
           "{\"connected\":%s,\"fps\":%.1f,\"kbps\":%.1f,\"sent\":%lu,"
           "\"drops\":%lu,\"target_ip\":\"%s\",\"target_port\":%u,"
           "\"rssi\":%d,\"ram_kb\":%lu,\"psram_kb\":%lu,\"uptime\":%lu}",
           st.connected ? "true" : "false", st.fps, st.kbps,
           (unsigned long)st.sent_frames, (unsigned long)st.drop_frames,
           st.target_ip, (unsigned)st.target_port, rssi, (unsigned long)ram_kb,
           (unsigned long)psram_kb, (unsigned long)uptime);

  httpd_resp_set_type(req, "application/json");
  return httpd_resp_send(req, buf, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t set_target_handler(httpd_req_t *req) {
  char query[128] = {};
  char ip[64] = {};
  char port_str[16] = {};

  if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK) {
    httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Missing query");
    return ESP_FAIL;
  }
  if (httpd_query_key_value(query, "ip", ip, sizeof(ip)) != ESP_OK) {
    httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Missing ip");
    return ESP_FAIL;
  }
  uint16_t port = DEFAULT_OPI6_PORT;
  if (httpd_query_key_value(query, "port", port_str, sizeof(port_str)) ==
      ESP_OK) {
    int p = atoi(port_str);
    if (p > 0 && p <= 65535)
      port = (uint16_t)p;
  }

  if (cam_ai_set_target(ip, port) != ESP_OK) {
    httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Invalid IP/Port");
    return ESP_FAIL;
  }
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_sendstr(req, "{\"ok\":true}");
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
          {.uri = "/",
           .method = HTTP_GET,
           .handler = root_handler,
           .user_ctx = NULL},
          {.uri = "/status",
           .method = HTTP_GET,
           .handler = status_handler,
           .user_ctx = NULL},
          {.uri = "/set_target",
           .method = HTTP_GET,
           .handler = set_target_handler,
           .user_ctx = NULL},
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
      ESP_LOGI(TAG, "Debug Stream Server started on port 81!");
    }
  }
}
