#include <Arduino.h>
#include <WiFi.h>
#include <TFT_eSPI.h>
#include <TJpg_Decoder.h>
#include <esp_heap_caps.h>

// =======================================================
// CAU HINH PHAN CUNG ESP32-TFT 3.5" (ST7796 480x320)
// =======================================================
static constexpr int SCREEN_W = 480;
static constexpr int SCREEN_H = 320;
static constexpr int BACKLIGHT_PIN = 27;

static constexpr int CAM_X = 0;
static constexpr int CAM_Y = 40;
static constexpr int CAM_W = 320;
static constexpr int CAM_H = 240;
static constexpr int SIDEBAR_X = 320;
static constexpr int SIDEBAR_W = 160;

// Bat Wi-Fi AP do ESP32-S3 Camera phat ra (IP co dinh 192.168.4.1:9001)
static const char *CAM_AP_SSID = "ESP32S3-CAM";
static const char *CAM_AP_PASS = "12345678";
static const char *CAM_TCP_HOST = "192.168.4.1";
static constexpr uint16_t CAM_TCP_PORT = 9001;

// Double-buffer 2 x 32KB (du cho QVGA 320x240 JPEG, chiem 64KB RAM)
static constexpr size_t MAX_JPG_BYTES = 32 * 1024;
static uint8_t *gJpgBuf[2] = {nullptr, nullptr};
static volatile size_t gJpgLen[2] = {0, 0};
static volatile int gReadyIdx = -1;
static volatile int gReadingIdx = -1;

static portMUX_TYPE gBufMux = portMUX_INITIALIZER_UNLOCKED;
static SemaphoreHandle_t gFrameSem = nullptr;

// Ping-pong DMA buffer cho tung khoi MCU 16x16 (2 x 512B = 1KB RAM DMA)
static uint16_t *gDmaBuf[2] = {nullptr, nullptr};
static int gDmaSel = 0;
static bool gUseDma = false;

TFT_eSPI tft = TFT_eSPI();

// =======================================================
// BANG MAU (RGB565)
// =======================================================
static inline uint16_t rgb565(uint8_t r, uint8_t g, uint8_t b) {
  return ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3);
}

static const uint16_t COL_BG       = rgb565(8, 12, 24);
static const uint16_t COL_SIDEBAR  = rgb565(13, 19, 36);
static const uint16_t COL_CARD     = rgb565(22, 31, 56);
static const uint16_t COL_BORDER   = rgb565(48, 68, 110);
static const uint16_t COL_CYAN     = rgb565(0, 215, 255);
static const uint16_t COL_GREEN    = rgb565(34, 215, 130);
static const uint16_t COL_AMBER    = rgb565(250, 185, 35);
static const uint16_t COL_RED      = rgb565(245, 72, 95);
static const uint16_t COL_MUTED    = rgb565(140, 158, 192);

// =======================================================
// TRANG THAI DUNG CHUNG GIUA CORE 0 (NET) & CORE 1 (TFT)
// =======================================================
static volatile bool gWifiOk = false;
static volatile bool gConnected = false;
static volatile bool gPaused = false;
static volatile bool gSidebarDirty = true;
static volatile char gPendingCmd = 0;
static volatile int gRssi = 0;

static float gDrawFps = 0.0f;
static volatile float gRxFps = 0.0f;
static volatile uint32_t gFrameKb = 0;
static uint32_t gFrameCount = 0;
static uint32_t gWinDrawFrames = 0;
static unsigned long gDrawFpsT0 = 0;
static bool gWaitingDrawn = false;
static String gLastCmd = "";

static const uint8_t kBrightnessPct[] = {30, 60, 85, 100};
static int gBrightnessIdx = 2;

static const char *kQualLabels[] = {"FAST", "BAL", "HD"};
static const char kQualCmds[] = {'1', '2', '3'};
static int gQualIdx = 1;

static void applyBrightness() {
  int pct = kBrightnessPct[gBrightnessIdx];
  int pwm = map(pct, 10, 100, 25, 255);
  analogWrite(BACKLIGHT_PIN, pwm);
}

// Callback ve tung khoi MCU JPEG voi SPI DMA ping-pong
static bool tftOutputCallback(int16_t x, int16_t y, uint16_t w, uint16_t h, uint16_t *bitmap) {
  if (y >= CAM_Y + CAM_H) return false;
  if (x >= CAM_X + CAM_W) return true;
  uint16_t drawW = (x + w > CAM_X + CAM_W) ? (CAM_X + CAM_W - x) : w;
  uint16_t drawH = (y + h > CAM_Y + CAM_H) ? (CAM_Y + CAM_H - y) : h;

  if (gUseDma && drawW == w && (size_t)drawW * drawH <= 16 * 16) {
    uint16_t *dst = gDmaBuf[gDmaSel];
    memcpy(dst, bitmap, (size_t)drawW * drawH * sizeof(uint16_t));
    tft.dmaWait();
    tft.pushImageDMA(x, y, drawW, drawH, dst);
    gDmaSel ^= 1;
  } else {
    if (gUseDma) tft.dmaWait();
    tft.pushImage(x, y, drawW, drawH, bitmap);
  }
  return true;
}

// =======================================================
// GIAO DIEN MAN HINH 480x320
// =======================================================
static void drawLeftChrome() {
  tft.fillRect(0, 0, CAM_W, CAM_Y, COL_SIDEBAR);
  tft.drawFastHLine(0, CAM_Y - 1, CAM_W, COL_BORDER);
  tft.setTextDatum(ML_DATUM);
  tft.setTextFont(2);
  tft.setTextColor(COL_CYAN, COL_SIDEBAR);
  tft.drawString(gUseDma ? "ESP32-S3 -> TFT (2-CORE DMA)" : "ESP32-S3 -> TFT (2-CORE)", 10, 20);

  tft.fillRect(0, CAM_Y + CAM_H, CAM_W, SCREEN_H - (CAM_Y + CAM_H), COL_SIDEBAR);
  tft.drawFastHLine(0, CAM_Y + CAM_H, CAM_W, COL_BORDER);
  tft.setTextDatum(MC_DATUM);
  tft.setTextFont(2);
  tft.setTextColor(COL_MUTED, COL_SIDEBAR);
  tft.drawString("STA -> " + String(CAM_AP_SSID) + " (192.168.4.1)", CAM_W / 2, CAM_Y + CAM_H + 20);
}

static void drawWaitingScreen() {
  tft.fillRect(CAM_X, CAM_Y, CAM_W, CAM_H, COL_BG);
  tft.drawRoundRect(16, CAM_Y + 26, CAM_W - 32, CAM_H - 52, 12, COL_BORDER);

  tft.setTextDatum(MC_DATUM);
  tft.setTextFont(4);
  tft.setTextColor(COL_AMBER, COL_BG);
  tft.drawString(gWifiOk ? "DANG NOI TCP CAM..." : "DANG TIM ESP32-S3...", CAM_W / 2, CAM_Y + 72);

  tft.setTextFont(2);
  tft.setTextColor(TFT_WHITE, COL_BG);
  tft.drawString("Wi-Fi: " + String(CAM_AP_SSID), CAM_W / 2, CAM_Y + 114);
  tft.setTextColor(COL_MUTED, COL_BG);
  tft.drawString("Host: " + String(CAM_TCP_HOST) + ":" + String(CAM_TCP_PORT), CAM_W / 2, CAM_Y + 140);
  tft.setTextColor(COL_GREEN, COL_BG);
  tft.drawString("Bat nguon ESP32-S3 Camera", CAM_W / 2, CAM_Y + 174);
  gWaitingDrawn = true;
}

static void drawButton(int x, int y, int w, int h, const String &label, uint16_t bg, uint16_t fg, uint16_t bdr) {
  tft.fillRoundRect(x, y, w, h, 10, bg);
  tft.drawRoundRect(x, y, w, h, 10, bdr);
  tft.setTextDatum(MC_DATUM);
  tft.setTextFont(2);
  tft.setTextColor(fg, bg);
  tft.drawString(label, x + w / 2, y + h / 2);
}

static void drawSidebar() {
  gSidebarDirty = false;
  bool linked = gConnected;
  tft.fillRect(SIDEBAR_X, 0, SIDEBAR_W, SCREEN_H, COL_SIDEBAR);
  tft.drawFastVLine(SIDEBAR_X, 0, SCREEN_H, COL_BORDER);

  uint16_t badgeBg = linked ? rgb565(10, 62, 40) : rgb565(68, 16, 24);
  uint16_t badgeFg = linked ? COL_GREEN : COL_RED;
  drawButton(SIDEBAR_X + 10, 10, 140, 32, linked ? "CAM LIVE" : (gWifiOk ? "WAIT TCP" : "NO WIFI"), badgeBg, badgeFg, badgeFg);

  tft.fillRoundRect(SIDEBAR_X + 10, 50, 140, 74, 10, COL_CARD);
  tft.drawRoundRect(SIDEBAR_X + 10, 50, 140, 74, 10, COL_BORDER);
  tft.setTextDatum(MC_DATUM);
  tft.setTextFont(2);
  tft.setTextColor(COL_CYAN, COL_CARD);
  tft.drawString("FPS: " + String(gDrawFps, 1), SIDEBAR_X + 80, 66);
  tft.setTextColor(TFT_WHITE, COL_CARD);
  tft.drawString("RX:" + String((int)gRxFps) + " | " + String((unsigned long)gFrameKb) + "KB", SIDEBAR_X + 80, 88);
  tft.setTextFont(1);
  tft.setTextColor(COL_MUTED, COL_CARD);
  tft.drawString(gWifiOk ? ("WiFi RSSI: " + String((int)gRssi) + " dBm") : "Dang ket noi AP...", SIDEBAR_X + 80, 110);

  drawButton(SIDEBAR_X + 10, 134, 140, 38,
             gPaused ? "RESUME" : "PAUSE",
             gPaused ? COL_AMBER : COL_CARD,
             gPaused ? COL_BG : TFT_WHITE,
             gPaused ? COL_AMBER : COL_CYAN);

  drawButton(SIDEBAR_X + 10, 180, 66, 38, "FLIP", COL_CARD, COL_CYAN, COL_BORDER);
  drawButton(SIDEBAR_X + 84, 180, 66, 38, "MIRR", COL_CARD, COL_CYAN, COL_BORDER);

  int pct = kBrightnessPct[gBrightnessIdx];
  uint16_t qCol = (gQualIdx == 0) ? COL_GREEN : ((gQualIdx == 1) ? COL_CYAN : COL_AMBER);
  drawButton(SIDEBAR_X + 10, 228, 66, 38, kQualLabels[gQualIdx], COL_CARD, qCol, qCol);
  drawButton(SIDEBAR_X + 84, 228, 66, 38, String(pct) + "%", COL_CARD, COL_AMBER, COL_BORDER);

  tft.fillRoundRect(SIDEBAR_X + 10, 276, 140, 34, 8, COL_BG);
  tft.setTextDatum(MC_DATUM);
  tft.setTextFont(1);
  tft.setTextColor(COL_GREEN, COL_BG);
  tft.drawString(gLastCmd.length() ? gLastCmd : ("Frames: " + String(gFrameCount)), SIDEBAR_X + 80, 293);
}

// =======================================================
// CORE 0 TASK: KET NOI WIFI STA + TCP CLIENT -> 192.168.4.1:9001
// =======================================================
static bool recvExact(WiFiClient &client, uint8_t *dst, size_t len, uint32_t timeoutMs = 2500) {
  size_t got = 0;
  unsigned long t0 = millis();
  while (got < len) {
    if (!client.connected()) return false;
    int avail = client.available();
    if (avail > 0) {
      int n = client.read(dst + got, min((size_t)avail, len - got));
      if (n <= 0) return false;
      got += (size_t)n;
      t0 = millis();
    } else {
      if (millis() - t0 > timeoutMs) return false;
      vTaskDelay(1);
    }
  }
  return true;
}

static void netRxTask(void *param) {
  WiFiClient client;
  uint32_t rxWinFrames = 0;
  unsigned long rxT0 = millis();
  unsigned long lastTryMs = 0;

  while (true) {
    bool wifiNow = (WiFi.status() == WL_CONNECTED);
    if (wifiNow != gWifiOk) {
      gWifiOk = wifiNow;
      gSidebarDirty = true;
      if (!wifiNow) {
        client.stop();
        gConnected = false;
        gRxFps = 0.0f;
        Serial.println("[Core0] Mat Wi-Fi ESP32S3-CAM, dang ket noi lai...");
      } else {
        Serial.printf("[Core0] Da ket noi Wi-Fi %s (IP %s)\n", CAM_AP_SSID, WiFi.localIP().toString().c_str());
      }
    }

    if (!wifiNow) {
      vTaskDelay(pdMS_TO_TICKS(200));
      continue;
    }

    if (!client.connected()) {
      if (gConnected) {
        gConnected = false;
        gRxFps = 0.0f;
        gSidebarDirty = true;
        Serial.println("[Core0] Mat ket noi TCP toi ESP32-S3, thu lai...");
      }
      if (millis() - lastTryMs >= 1000) {
        lastTryMs = millis();
        if (client.connect(CAM_TCP_HOST, CAM_TCP_PORT, 2000)) {
          client.setNoDelay(true);
          gConnected = true;
          rxWinFrames = 0;
          rxT0 = millis();
          gRssi = WiFi.RSSI();
          gSidebarDirty = true;
          Serial.printf("[Core0] Da noi TCP %s:%u!\n", CAM_TCP_HOST, CAM_TCP_PORT);
        }
      }
      vTaskDelay(pdMS_TO_TICKS(20));
      continue;
    }

    // Gui lenh 2 chieu (FLIP / MIRROR / FAST-BAL-HD) sang ESP32-S3
    char cmd = gPendingCmd;
    if (cmd != 0) {
      gPendingCmd = 0;
      client.write((uint8_t)cmd);
    }

    if (client.available() < 4) {
      vTaskDelay(1);
      continue;
    }

    uint8_t hdr[4];
    if (!recvExact(client, hdr, 4, 2000)) {
      client.stop();
      continue;
    }
    uint32_t jpgLen = ((uint32_t)hdr[0] << 24) | ((uint32_t)hdr[1] << 16) |
                      ((uint32_t)hdr[2] << 8) | (uint32_t)hdr[3];
    if (jpgLen == 0 || jpgLen > MAX_JPG_BYTES) {
      Serial.printf("[Core0] Frame loi (%lu B) -> reset\n", (unsigned long)jpgLen);
      client.stop();
      continue;
    }

    int writeIdx = 0;
    portENTER_CRITICAL(&gBufMux);
    writeIdx = (gReadingIdx == 0) ? 1 : 0;
    portEXIT_CRITICAL(&gBufMux);

    if (!recvExact(client, gJpgBuf[writeIdx], jpgLen, 2500)) {
      client.stop();
      continue;
    }

    portENTER_CRITICAL(&gBufMux);
    gJpgLen[writeIdx] = jpgLen;
    gReadyIdx = writeIdx;
    portEXIT_CRITICAL(&gBufMux);
    gFrameKb = (jpgLen + 512) / 1024;
    xSemaphoreGive(gFrameSem);

    rxWinFrames++;
    unsigned long dt = millis() - rxT0;
    if (dt >= 1000) {
      gRxFps = (float)rxWinFrames * 1000.0f / (float)dt;
      gRssi = WiFi.RSSI();
      rxWinFrames = 0;
      rxT0 = millis();
    }
  }
}

// =======================================================
// CAM UNG XPT2046 (CORE 1)
// =======================================================
static void handleTouch(unsigned long now) {
  static unsigned long lastTapMs = 0;
  uint16_t rx = 0, ry = 0;
  if (!tft.getTouch(&rx, &ry)) return;
  if (now - lastTapMs < 260) return;

  int tx = constrain(SCREEN_W - (int)rx, 0, SCREEN_W - 1);
  int ty = constrain((int)ry, 0, SCREEN_H - 1);

  if (tx >= SIDEBAR_X) {
    if (ty >= 132 && ty <= 176) {
      gPaused = !gPaused;
      gLastCmd = gPaused ? "DA TAM DUNG" : "DANG PHAT LIVE";
      gSidebarDirty = true;
      lastTapMs = now;
    } else if (ty >= 178 && ty <= 222) {
      if (tx < SIDEBAR_X + 80) {
        gPendingCmd = 'F';
        gLastCmd = gConnected ? "CMD -> FLIP CAM" : "CHUA KET NOI CAM";
      } else {
        gPendingCmd = 'M';
        gLastCmd = gConnected ? "CMD -> MIRROR" : "CHUA KET NOI CAM";
      }
      gSidebarDirty = true;
      lastTapMs = now;
    } else if (ty >= 226 && ty <= 272) {
      if (tx < SIDEBAR_X + 80) {
        gQualIdx = (gQualIdx + 1) % 3;
        gPendingCmd = kQualCmds[gQualIdx];
        gLastCmd = String("QUAL -> ") + kQualLabels[gQualIdx];
      } else {
        gBrightnessIdx = (gBrightnessIdx + 1) % 4;
        applyBrightness();
        gLastCmd = "BRIGHT " + String(kBrightnessPct[gBrightnessIdx]) + "%";
      }
      gSidebarDirty = true;
      lastTapMs = now;
    }
  }
}

// =======================================================
// SETUP & LOOP (CORE 1: DECODE JPEG + SPI DMA)
// =======================================================
void setup() {
  Serial.begin(115200);
  delay(200);

  pinMode(BACKLIGHT_PIN, OUTPUT);
  analogWriteFrequency(BACKLIGHT_PIN, 40000);
  applyBrightness();

  tft.begin();
  tft.setRotation(1);
  tft.setSwapBytes(true);
  tft.fillScreen(COL_BG);

  uint16_t cal[5] = {300, 3600, 300, 3600, 1};
  tft.setTouch(cal);

  TJpgDec.setJpgScale(1);
  TJpgDec.setCallback(tftOutputCallback);

  gDmaBuf[0] = (uint16_t *)heap_caps_malloc(16 * 16 * sizeof(uint16_t), MALLOC_CAP_DMA);
  gDmaBuf[1] = (uint16_t *)heap_caps_malloc(16 * 16 * sizeof(uint16_t), MALLOC_CAP_DMA);
  if (gDmaBuf[0] && gDmaBuf[1] && tft.initDMA()) {
    gUseDma = true;
    Serial.println("[TFT] SPI DMA enabled!");
  }

  gJpgBuf[0] = (uint8_t *)malloc(MAX_JPG_BYTES);
  gJpgBuf[1] = (uint8_t *)malloc(MAX_JPG_BYTES);
  gFrameSem = xSemaphoreCreateBinary();

  // Bat Wi-Fi STA ket noi thang vao AP cua ESP32-S3 Camera
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.setSleep(false);
  WiFi.begin(CAM_AP_SSID, CAM_AP_PASS);

  drawLeftChrome();
  drawWaitingScreen();
  drawSidebar();
  gDrawFpsT0 = millis();

  xTaskCreatePinnedToCore(netRxTask, "net_rx", 6144, nullptr, 2, nullptr, 0);

  Serial.println("==========================================");
  Serial.printf("ESP32-TFT STA -> AP: %s\n", CAM_AP_SSID);
  Serial.printf("TCP Target         : %s:%u\n", CAM_TCP_HOST, CAM_TCP_PORT);
  Serial.printf("Free Heap          : %lu bytes\n", (unsigned long)ESP.getFreeHeap());
  Serial.println("==========================================");
}

void loop() {
  unsigned long now = millis();
  handleTouch(now);

  if (!gConnected) {
    if (!gWaitingDrawn) {
      gDrawFps = 0.0f;
      drawWaitingScreen();
      gSidebarDirty = true;
    }
  } else {
    gWaitingDrawn = false;
    if (xSemaphoreTake(gFrameSem, pdMS_TO_TICKS(15)) == pdTRUE) {
      int idx = -1;
      size_t len = 0;
      portENTER_CRITICAL(&gBufMux);
      if (gReadyIdx >= 0) {
        idx = gReadyIdx;
        gReadyIdx = -1;
        gReadingIdx = idx;
        len = gJpgLen[idx];
      }
      portEXIT_CRITICAL(&gBufMux);

      if (idx >= 0 && len > 0 && gJpgBuf[idx] != nullptr) {
        if (!gPaused) {
          tft.startWrite();
          TJpgDec.drawJpg(CAM_X, CAM_Y, gJpgBuf[idx], len);
          if (gUseDma) tft.dmaWait();
          tft.endWrite();
        }
        portENTER_CRITICAL(&gBufMux);
        gReadingIdx = -1;
        portEXIT_CRITICAL(&gBufMux);

        gFrameCount++;
        gWinDrawFrames++;
        unsigned long dt = millis() - gDrawFpsT0;
        if (dt >= 1000) {
          gDrawFps = (float)gWinDrawFrames * 1000.0f / (float)dt;
          gWinDrawFrames = 0;
          gDrawFpsT0 = millis();
          gSidebarDirty = true;
        }
      }
    }
  }

  if (gSidebarDirty) {
    drawSidebar();
  }
}
