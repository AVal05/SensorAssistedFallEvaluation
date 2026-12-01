/* SAFE band — data logger + on-device fall detector.
 * Hardware (ordered): Seeed XIAO nRF52840 Sense (102010469, on-board LSM6DS3TR-C)
 *                     DFRobot SEN0518 Gravity: MAX30102 heart-rate/SpO2 module (I2C 0x57, 3.3 V OK)
 * Wiring SEN0518 -> XIAO: VCC->3V3, GND->GND, D/T->SDA (D4), C/T->SCL (D5)  [check against Seeed's XIAO pinout]
 * The on-board IMU sits on the internal bus Wire1; the library selects it only when the board macro
 * TARGET_SEEED_XIAO_NRF52840_SENSE is defined (Seeed "nRF52 mbed-enabled" board package). If "#ERR imu begin"
 * prints, switch to that board package. The SEN0518 uses the external Wire bus, so the two never collide.
 *
 * Libraries (APIs checked against their source, Nov 2026):
 *   Seeed_Arduino_LSM6DS3   (github.com/Seeed-Studio/Seeed_Arduino_LSM6DS3)  — IMU at I2C 0x6A
 *   DFRobot_BloodOxygen_S   (github.com/DFRobot/DFRobot_BloodOxygen_S)       — MAX30102 module at I2C 0x57,
 *                            updates HR/SpO2 every 4 s, reports -1 when invalid; signal-quality API not on HW V2.0.
 * Before building: python tools/make_arduino_sketch.py   (copies firmware/src + firmware/generated into ./src)
 *
 * Serial output (115200 baud), parsed by tools/serial_logger.py into the docs/DATA_SPEC.md session format:
 *   I,t_us,ax,ay,az,gx,gy,gz      raw int16 IMU counts, one line per sample
 *   H,t_us,bpm,spo2               PPG module output (every PPG_PERIOD_MS)
 *   M,t_us,button                 cancel/marker button pressed
 *   E,t_us,event_mask,score       detector events (2 candidate, 4 alert, 8 cancelled, 16 rejected)
 *
 * SET THESE TO YOUR WIRING — they are not known yet (hardware on backlog):
 */
#define PIN_BUTTON  -1     /* cancel / marker button, active LOW with INPUT_PULLUP. -1 = not wired */
#define PIN_BUZZER  -1     /* buzzer/vibration driver, active HIGH. -1 = not wired */
#define USE_PPG      1     /* 0 if the MAX30102 module is not connected */
#define PPG_PERIOD_MS 4000 /* module updates every 4 s (DFRobot example) */

#include <Wire.h>
#include <LSM6DS3.h>
#if USE_PPG
#include "DFRobot_BloodOxygen_S.h"
DFRobot_BloodOxygen_S_I2C ppg(&Wire, 0x57);
#endif
extern "C" {
#include "src/fd_detector.h"
}

LSM6DS3 imu(I2C_MODE, 0x6A);
static fd_ctx_t det;
static uint32_t last_ppg = 0, last_btn = 0;

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 3000) {}
  /* Must match config/device.toml [imu]; tools/validate_recording.py checks the measured rate. */
  imu.settings.accelSampleRate = 52;  imu.settings.gyroSampleRate = 52;
  imu.settings.accelRange = 16;       imu.settings.gyroRange = 2000;
  if (imu.begin() != 0) { Serial.println("#ERR imu begin"); }
#if USE_PPG
  if (!ppg.begin()) Serial.println("#ERR ppg begin"); else ppg.sensorStartCollect();
#endif
  if (PIN_BUTTON >= 0) pinMode(PIN_BUTTON, INPUT_PULLUP);
  if (PIN_BUZZER >= 0) { pinMode(PIN_BUZZER, OUTPUT); digitalWrite(PIN_BUZZER, LOW); }
  fd_init(&det);
  Serial.println("#SAFE band v1: I,t_us,ax,ay,az,gx,gy,gz");
}

static void emit_event(int ev, uint32_t t) {
  Serial.print("E,"); Serial.print(t); Serial.print(','); Serial.print(ev); Serial.print(','); Serial.println(det.score, 4);
  if (PIN_BUZZER >= 0) {
    if (ev & FD_EV_CANDIDATE) digitalWrite(PIN_BUZZER, HIGH);                 /* local warning during cancel window */
    if (ev & (FD_EV_CANCELLED | FD_EV_ALERT | FD_EV_REJECTED)) digitalWrite(PIN_BUZZER, LOW);
  }
  /* FD_EV_ALERT: send BLE alert here (payload suggestion: score, fd_hr_baseline(&det), det.hr_now). */
}

void loop() {
  uint8_t st = 0;
  imu.readRegister(&st, LSM6DS3_ACC_GYRO_STATUS_REG);
  if ((st & 0x03) == 0x03) {                         /* XLDA (0x01) and GDA (0x02): new accel+gyro sample */
    uint32_t t = micros();
    int16_t a[3] = {imu.readRawAccelX(), imu.readRawAccelY(), imu.readRawAccelZ()};
    int16_t g[3] = {imu.readRawGyroX(), imu.readRawGyroY(), imu.readRawGyroZ()};
    Serial.print("I,"); Serial.print(t);
    for (int i = 0; i < 3; i++) { Serial.print(','); Serial.print(a[i]); }
    for (int i = 0; i < 3; i++) { Serial.print(','); Serial.print(g[i]); }
    Serial.println();
    int ev = fd_push_raw(&det, a, g);
    if (ev & ~FD_EV_WINDOW) emit_event(ev, t);
  }
  if (PIN_BUTTON >= 0 && digitalRead(PIN_BUTTON) == LOW && millis() - last_btn > 300) {
    last_btn = millis(); uint32_t t = micros();
    Serial.print("M,"); Serial.print(t); Serial.println(",button");
    int ev = fd_user_cancel(&det); if (ev) emit_event(ev, t);
  }
#if USE_PPG
  if (millis() - last_ppg >= PPG_PERIOD_MS) {
    last_ppg = millis(); ppg.getHeartbeatSPO2();
    int bpm = ppg._sHeartbeatSPO2.Heartbeat, spo2 = ppg._sHeartbeatSPO2.SPO2;
    Serial.print("H,"); Serial.print(micros()); Serial.print(','); Serial.print(bpm); Serial.print(','); Serial.println(spo2);
    fd_push_hr(&det, (float)bpm, bpm > 0);
  }
#endif
}
