#include <Arduino.h>
#include <DHT.h>
#include <esp_sleep.h>
#include <esp_task_wdt.h>
#include "model_int8.h"

#define DHTPIN 15
#define DHTTYPE DHT22
#define MQ2_PIN 34
#define LED_ALERT 2
#define LED_OK 4
#define BTN_MODE 14

#define WINDOW_SIZE 5
#define SAMPLE_INTERVAL_MS 2000
#define SLEEP_CYCLE_SECONDS 10
#define WDT_TIMEOUT_SEC 15

DHT dht(DHTPIN, DHTTYPE);

static float tempBuf[WINDOW_SIZE];
static float humBuf[WINDOW_SIZE];
static float gasBuf[WINDOW_SIZE];
static int bufCount = 0;
static int bufIndex = 0;
static float lastValidTemp = 23.0f;
static float lastValidHum = 46.0f;
static int activeCycles = 0;

static const char* CLASS_LABELS[OUT_DIM] = {
  "Normal",
  "Thermal Drift",
  "Gas Hazard"
};

// Average 3 ADC samples to attenuate quantization and analog noise on MQ2
float readFilteredGasPpm() {
  uint32_t adcSum = 0;
  for (int i = 0; i < 3; i++) {
    adcSum += analogRead(MQ2_PIN);
    delay(5);
  }
  float adcAvg = adcSum / 3.0f;
  // Map 12-bit ESP32 ADC (0..4095) to calibrated 50..1000 ppm range
  return 50.0f + (adcAvg / 4095.0f) * 950.0f;
}

int8_t quantizeScalar(float val) {
  int32_t q = (int32_t)lroundf(val);
  if (q > 127) return 127;
  if (q < -127) return -127;
  return (int8_t)q;
}

// Pure integer Int8 -> Int32 MAC inference matching Python evaluation
int runInferenceInt8(const float features[IN_DIM], int32_t outLogits[OUT_DIM]) {
  int8_t qIn[IN_DIM];
  for (int i = 0; i < IN_DIM; i++) {
    float norm = (features[i] - FEAT_MEAN_Q[i]) / FEAT_STD_Q[i];
    qIn[i] = quantizeScalar(norm / INPUT_SCALE);
  }

  int8_t qA1[H1_DIM];
  for (int j = 0; j < H1_DIM; j++) {
    int32_t acc = B1_INT32[j];
    for (int i = 0; i < IN_DIM; i++) {
      acc += (int32_t)qIn[i] * (int32_t)W1_INT8[i * H1_DIM + j];
    }
    if (acc < 0) acc = 0;
    int32_t scaled = (int32_t)(((int64_t)acc * (int64_t)M1_Q16 + 32768) >> 16);
    if (scaled > 127) scaled = 127;
    qA1[j] = (int8_t)scaled;
  }

  int8_t qA2[H2_DIM];
  for (int j = 0; j < H2_DIM; j++) {
    int32_t acc = B2_INT32[j];
    for (int i = 0; i < H1_DIM; i++) {
      acc += (int32_t)qA1[i] * (int32_t)W2_INT8[i * H2_DIM + j];
    }
    if (acc < 0) acc = 0;
    int32_t scaled = (int32_t)(((int64_t)acc * (int64_t)M2_Q16 + 32768) >> 16);
    if (scaled > 127) scaled = 127;
    qA2[j] = (int8_t)scaled;
  }

  int bestClass = 0;
  for (int j = 0; j < OUT_DIM; j++) {
    int32_t acc = B3_INT32[j];
    for (int i = 0; i < H2_DIM; i++) {
      acc += (int32_t)qA2[i] * (int32_t)W3_INT8[i * OUT_DIM + j];
    }
    outLogits[j] = acc;
    if (acc > outLogits[bestClass]) {
      bestClass = j;
    }
  }
  return bestClass;
}

void publishMqttTelemetry(int predClass, float temp, float hum, float gas, uint32_t inferUs) {
  const char* topic = (predClass == 0) ? "aiot/env/node1/telemetry" : "aiot/env/node1/alerts";
  Serial.print("{\"topic\":\"");
  Serial.print(topic);
  Serial.print("\",\"state\":\"");
  Serial.print(CLASS_LABELS[predClass]);
  Serial.print("\",\"temp_c\":");
  Serial.print(temp, 2);
  Serial.print(",\"humidity_pct\":");
  Serial.print(hum, 2);
  Serial.print(",\"gas_ppm\":");
  Serial.print(gas, 1);
  Serial.print(",\"latency_us\":");
  Serial.print(inferUs);
  Serial.println("}");
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_ALERT, OUTPUT);
  pinMode(LED_OK, OUTPUT);
  pinMode(BTN_MODE, INPUT_PULLUP);
  analogReadResolution(12);
  dht.begin();

  esp_task_wdt_config_t wdtConfig = {
    .timeout_ms = WDT_TIMEOUT_SEC * 1000,
    .idle_core_mask = 0,
    .trigger_panic = true
  };
  esp_task_wdt_init(&wdtConfig);
  esp_task_wdt_add(NULL);

  Serial.println("AIoT Environmental Anomaly Node Initialized (Int8 QAT)");
}

void loop() {
  esp_task_wdt_reset();

  float temp = dht.readTemperature();
  float hum = dht.readHumidity();
  if (isnan(temp) || isnan(hum)) {
    // Zero-order hold fallback for dropped DHT22 frame
    temp = lastValidTemp;
    hum = lastValidHum;
  } else {
    lastValidTemp = temp;
    lastValidHum = hum;
  }

  float gas = readFilteredGasPpm();

  // Optional button press injects elevated gas stress test
  if (digitalRead(BTN_MODE) == LOW) {
    gas += 350.0f;
  }

  tempBuf[bufIndex] = temp;
  humBuf[bufIndex] = hum;
  gasBuf[bufIndex] = gas;
  bufIndex = (bufIndex + 1) % WINDOW_SIZE;
  if (bufCount < WINDOW_SIZE) bufCount++;

  if (bufCount == WINDOW_SIZE) {
    int oldest = bufIndex;
    int newest = (bufIndex + WINDOW_SIZE - 1) % WINDOW_SIZE;

    float tempSum = 0.0f;
    float gasSum = 0.0f;
    for (int i = 0; i < WINDOW_SIZE; i++) {
      tempSum += tempBuf[i];
      gasSum += gasBuf[i];
    }

    float features[IN_DIM] = {
      tempBuf[newest],
      humBuf[newest],
      gasBuf[newest],
      tempBuf[newest] - tempBuf[oldest],
      humBuf[newest] - humBuf[oldest],
      gasBuf[newest] - gasBuf[oldest],
      tempSum / WINDOW_SIZE,
      gasSum / WINDOW_SIZE,
      (tempBuf[newest] - 22.0f) * (gasBuf[newest] / 250.0f)
    };

    int32_t logits[OUT_DIM];
    uint32_t t0 = micros();
    int pred = runInferenceInt8(features, logits);
    uint32_t inferUs = micros() - t0;

    digitalWrite(LED_ALERT, pred != 0 ? HIGH : LOW);
    digitalWrite(LED_OK, pred == 0 ? HIGH : LOW);

    // Transmit on anomaly immediately, or every 5th cycle as compressed heartbeat
    if (pred != 0 || (activeCycles % 5 == 0)) {
      publishMqttTelemetry(pred, temp, hum, gas, inferUs);
    }
  }

  activeCycles++;
  delay(SAMPLE_INTERVAL_MS);

  // Light-sleep duty cycle demonstration between burst windows
  if (activeCycles >= 10) {
    activeCycles = 0;
    Serial.println("[DUTY_CYCLE] Entering low-power sleep window...");
    Serial.flush();
    esp_sleep_enable_timer_wakeup((uint64_t)SLEEP_CYCLE_SECONDS * 1000000ULL);
    esp_light_sleep_start();
  }
}
