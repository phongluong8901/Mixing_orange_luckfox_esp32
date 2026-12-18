#include <Arduino.h>
#include <LovyanGFX.hpp>
#include <WiFi.h>
#include <esp_heap_caps.h>

// =======================================================
// PINOUT CHUAN CUA BO JXL-ESP32S3-SPI (GC9A01 240x240 ROUND)
// =======================================================
#define LCD_SCLK 3
#define LCD_MOSI 10
#define LCD_MISO -1
#define LCD_DC   18
#define LCD_CS   2
#define LCD_RST  21
#define LCD_BL   42

#define TP_SDA   8
#define TP_SCL   9
#define TP_INT   11
#define TP_RST   0

#define SW_UP    14
#define SW_PW    15
#define SW_DOWN  16

// Bat Wi-Fi AP do ESP32-S3 Camera phat ra (192.168.4.1:9001)
static const char *CAM_AP_SSID = "ESP32S3-CAM";
static const char *CAM_AP_PASS = "12345678";
static const char *CAM_TCP_HOST = "192.168.4.1";
static constexpr uint16_t CAM_TCP_PORT = 9001;

class LGFX : public lgfx::LGFX_Device {
  lgfx::Panel_GC9A01 _panel_instance;
  lgfx::Bus_SPI _bus_instance;
  lgfx::Light_PWM _light_instance;
  lgfx::Touch_CST816S _touch_instance;

public:
  LGFX(void) {
    {
      auto cfg = _bus_instance.config();
      cfg.spi_host = SPI2_HOST;
      cfg.spi_mode = 0;
      cfg.freq_write = 80000000;
      cfg.freq_read = 20000000;
      cfg.spi_3wire = true;
      cfg.use_lock = true;
      cfg.dma_channel = SPI_DMA_CH_AUTO;
      cfg.pin_sclk = LCD_SCLK;
      cfg.pin_mosi = LCD_MOSI;
      cfg.pin_miso = LCD_MISO;
      cfg.pin_dc = LCD_DC;
      _bus_instance.config(cfg);
      _panel_instance.setBus(&_bus_instance);
    }

    {
      auto cfg = _panel_instance.config();
      cfg.pin_cs = LCD_CS;
      cfg.pin_rst = LCD_RST;
      cfg.pin_busy = -1;
      cfg.panel_width = 240;
      cfg.panel_height = 240;
      cfg.offset_x = 0;
      cfg.offset_y = 0;
      cfg.offset_rotation = 0;
      cfg.readable = false;
      cfg.invert = true;
      cfg.rgb_order = false;
      cfg.dlen_16bit = false;
      cfg.bus_shared = false;
      _panel_instance.config(cfg);
    }

    {
      auto cfg = _light_instance.config();
      cfg.pin_bl = LCD_BL;
      cfg.invert = false;
      cfg.freq = 5000;
      cfg.pwm_channel = 1;
      _light_instance.config(cfg);
      _panel_instance.setLight(&_light_instance);
    }

    {
      auto cfg = _touch_instance.config();
      cfg.x_min = 0;
      cfg.x_max = 239;
      cfg.y_min = 0;
      cfg.y_max = 239;
      cfg.pin_int = TP_INT;
      cfg.pin_rst = TP_RST;
      cfg.bus_shared = false;
      cfg.i2c_port = 0;
      cfg.i2c_addr = 0x15;
      cfg.pin_sda = TP_SDA;
      cfg.pin_scl = TP_SCL;
      cfg.freq = 400000;
      _touch_instance.config(cfg);
      _panel_instance.setTouch(&_touch_instance);
    }

    setPanel(&_panel_instance);
  }
};

LGFX tft;
LGFX_Sprite canvas(&tft);

// Double-buffer JPEG trong PSRAM (2 x 48KB)
static constexpr size_t MAX_JPG_BYTES = 48 * 1024;
static uint8_t *gJpgBuf[2] = {nullptr, nullptr};
static volatile size_t gJpgLen[2] = {0, 0};
static volatile int gReadyIdx = -1;
static volatile int gReadingIdx = -1;
static portMUX_TYPE gBufMux = portMUX_INITIALIZER_UNLOCKED;
static SemaphoreHandle_t gFrameSem = nullptr;

// Trang thai he thong
static volatile bool gWifiOk = false;
static volatile bool gConnected = false;
static volatile bool gPaused = false;
static volatile char gPendingCmd = 0;
static volatile int gRssi = 0;

static float gDrawFps = 0.0f;
static uint32_t gWinFrames = 0;
static unsigned long gFpsT0 = 0;
static String gToastText = "";
static unsigned long gToastUntil = 0;

static const uint8_t kBrightVals[] = {75, 145, 210, 255};
static const uint8_t kBrightPct[] = {30, 60, 85, 100};
static int gBrightIdx = 2;

static const char *kQualLabels[] = {"FAST", "BAL", "HD"};
static const char kQualCmds[] = {'1', '2', '3'};
static int gQualIdx = 1;

static void showToast(const String &msg, unsigned long ms = 1400) {
  gToastText = msg;
  gToastUntil = millis() + ms;
}

// =======================================================
// CORE 0: WIFI STA + TCP CLIENT -> 192.168.4.1:9001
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
  unsigned long lastTryMs = 0;
  unsigned long rssiT0 = millis();

  while (true) {
    bool wifiNow = (WiFi.status() == WL_CONNECTED);
    if (wifiNow != gWifiOk) {
      gWifiOk = wifiNow;
      if (!wifiNow) {
        client.stop();
        gConnected = false;
        Serial.println("[Circle Core0] Mat Wi-Fi ESP32S3-CAM, dang noi lai...");
      } else {
        Serial.printf("[Circle Core0] Da noi Wi-Fi %s (IP %s)\n",
                      CAM_AP_SSID, WiFi.localIP().toString().c_str());
      }
    }

    if (!wifiNow) {
      vTaskDelay(pdMS_TO_TICKS(200));
      continue;
    }

    if (!client.connected()) {
      if (gConnected) {
        gConnected = false;
        Serial.println("[Circle Core0] Mat ket noi TCP, thu lai...");
      }
      if (millis() - lastTryMs >= 1000) {
        lastTryMs = millis();
        if (client.connect(CAM_TCP_HOST, CAM_TCP_PORT, 2000)) {
          client.setNoDelay(true);
          gConnected = true;
          gRssi = WiFi.RSSI();
          Serial.printf("[Circle Core0] Da noi TCP %s:%u!\n", CAM_TCP_HOST, CAM_TCP_PORT);
        }
      }
      vTaskDelay(pdMS_TO_TICKS(20));
      continue;
    }

    // Gui lenh 2 chieu sang ESP32-S3 Camera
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
    xSemaphoreGive(gFrameSem);

    if (millis() - rssiT0 >= 1500) {
      gRssi = WiFi.RSSI();
      rssiT0 = millis();
    }
  }
}

// =======================================================
// VE MAN HINH CHO & HUD TRON 240x240
// =======================================================
static void drawWaitingCircle(unsigned long now) {
  canvas.fillSprite(TFT_BLACK);
  canvas.drawCircle(120, 120, 118, gWifiOk ? TFT_CYAN : TFT_ORANGE);
  canvas.drawCircle(120, 120, 114, 0x2104);

  // Vong radar xoay nhe
  int ang = (now / 12) % 360;
  canvas.drawArc(120, 120, 98, 94, ang, ang + 75, TFT_CYAN);

  canvas.setTextDatum(middle_center);
  canvas.setTextColor(TFT_CYAN);
  canvas.setTextSize(2);
  canvas.drawString("ESP32 CIRCLE", 120, 74);

  canvas.setTextSize(1);
  canvas.setTextColor(gWifiOk ? TFT_GREEN : TFT_YELLOW);
  canvas.drawString(gWifiOk ? "DANG NOI TCP CAM..." : "DANG TIM ESP32S3-CAM", 120, 112);

  canvas.setTextColor(TFT_LIGHTGREY);
  canvas.drawString("WiFi: ESP32S3-CAM", 120, 138);
  canvas.drawString("TCP: 192.168.4.1:9001", 120, 156);

  canvas.setTextColor(0x7BEF);
  canvas.drawString("Cham: Giua=Pause | Trai=Flip", 120, 184);
  canvas.pushSprite(0, 0);
}

static void drawRoundHudOverlay(unsigned long now) {
  // Vien trang thai mong bao quanh man hinh tron
  uint16_t ringCol = gPaused ? TFT_YELLOW : TFT_GREEN;
  canvas.drawCircle(120, 120, 119, ringCol);
  canvas.drawCircle(120, 120, 118, ringCol);

  // Pill nho tren dinh: FPS + RSSI
  canvas.fillRoundRect(70, 8, 100, 18, 9, 0x10A2);
  canvas.setTextDatum(middle_center);
  canvas.setTextSize(1);
  canvas.setTextColor(TFT_CYAN);
  canvas.drawString(String(gDrawFps, 1) + " FPS  " + String((int)gRssi) + "dB", 120, 17);

  // Toast thong bao o day khi bam nut / cham
  if (now < gToastUntil && gToastText.length() > 0) {
    canvas.fillRoundRect(56, 204, 128, 22, 11, 0x10A2);
    canvas.drawRoundRect(56, 204, 128, 22, 11, TFT_CYAN);
    canvas.setTextColor(TFT_WHITE);
    canvas.drawString(gToastText, 120, 215);
  }
}

// =======================================================
// CAM UNG CST816S & 3 NUT CUNG (SW_UP / SW_PW / SW_DOWN)
// =======================================================
static void handleInputs(unsigned long now) {
  static unsigned long lastActMs = 0;
  if (now - lastActMs < 280) return;

  // 1. Nut cung
  if (digitalRead(SW_PW) == LOW) {
    gPaused = !gPaused;
    showToast(gPaused ? "PAUSED" : "LIVE");
    lastActMs = now;
    return;
  }
  if (digitalRead(SW_UP) == LOW) {
    gPendingCmd = 'F';
    showToast("FLIP CAM");
    lastActMs = now;
    return;
  }
  if (digitalRead(SW_DOWN) == LOW) {
    gQualIdx = (gQualIdx + 1) % 3;
    gPendingCmd = kQualCmds[gQualIdx];
    showToast(String("QUAL: ") + kQualLabels[gQualIdx]);
    lastActMs = now;
    return;
  }

  // 2. Cam ung dien dung CST816S
  int32_t tx = 0, ty = 0;
  if (tft.getTouch(&tx, &ty)) {
    if (ty < 65) {
      gBrightIdx = (gBrightIdx + 1) % 4;
      tft.setBrightness(kBrightVals[gBrightIdx]);
      showToast("BRIGHT " + String(kBrightPct[gBrightIdx]) + "%");
    } else if (tx < 80) {
      gPendingCmd = 'F';
      showToast("FLIP CAM");
    } else if (tx > 160) {
      gQualIdx = (gQualIdx + 1) % 3;
      gPendingCmd = kQualCmds[gQualIdx];
      showToast(String("QUAL: ") + kQualLabels[gQualIdx]);
    } else {
      gPaused = !gPaused;
      showToast(gPaused ? "PAUSED" : "LIVE");
    }
    lastActMs = now;
  }
}

// =======================================================
// SETUP & LOOP (CORE 1: DECODE JPEG -> SPRITE -> DMA PUSH)
// =======================================================
void setup() {
  Serial.begin(115200);
  delay(150);

  pinMode(SW_UP, INPUT_PULLUP);
  pinMode(SW_PW, INPUT_PULLUP);
  pinMode(SW_DOWN, INPUT_PULLUP);

  tft.init();
  tft.setRotation(0);
  tft.setBrightness(kBrightVals[gBrightIdx]);
  tft.fillScreen(TFT_BLACK);

  // Tao sprite 240x240 16-bit trong PSRAM (chong nhap nhay hoan toan)
  canvas.setPsram(true);
  canvas.setColorDepth(16);
  canvas.createSprite(240, 240);

  gJpgBuf[0] = (uint8_t *)ps_malloc(MAX_JPG_BYTES);
  gJpgBuf[1] = (uint8_t *)ps_malloc(MAX_JPG_BYTES);
  gFrameSem = xSemaphoreCreateBinary();

  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.setSleep(false);
  WiFi.begin(CAM_AP_SSID, CAM_AP_PASS);

  gFpsT0 = millis();
  xTaskCreatePinnedToCore(netRxTask, "circle_rx", 6144, nullptr, 2, nullptr, 0);

  Serial.println("==========================================");
  Serial.printf("ESP32-S3 CIRCLE -> AP: %s (%s:%u)\n", CAM_AP_SSID, CAM_TCP_HOST, CAM_TCP_PORT);
  Serial.println("==========================================");
}

void loop() {
  unsigned long now = millis();
  handleInputs(now);

  if (!gConnected) {
    static unsigned long lastWaitDraw = 0;
    if (now - lastWaitDraw >= 60) {
      lastWaitDraw = now;
      gDrawFps = 0.0f;
      drawWaitingCircle(now);
    }
    return;
  }

  if (xSemaphoreTake(gFrameSem, pdMS_TO_TICKS(20)) == pdTRUE) {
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
        // Can giua anh 320x240 vao man tron 240x240 (offset x=-40, ty le 1:1 sac net)
        canvas.drawJpg(gJpgBuf[idx], len, -40, 0);
        drawRoundHudOverlay(now);
        canvas.pushSprite(0, 0);
      }
      portENTER_CRITICAL(&gBufMux);
      gReadingIdx = -1;
      portEXIT_CRITICAL(&gBufMux);

      gWinFrames++;
      unsigned long dt = millis() - gFpsT0;
      if (dt >= 1000) {
        gDrawFps = (float)gWinFrames * 1000.0f / (float)dt;
        gWinFrames = 0;
        gFpsT0 = millis();
      }
    }
  }
}
