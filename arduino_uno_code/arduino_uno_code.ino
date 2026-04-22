#include <Wire.h>

#define ADXL345_ADDR 0x1D

unsigned long startTime;

void writeRegister(byte reg, byte value) {
  Wire.beginTransmission(ADXL345_ADDR);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

void readXYZ(int16_t &x, int16_t &y, int16_t &z) {
  Wire.beginTransmission(ADXL345_ADDR);
  Wire.write(0x32); // DATAX0
  Wire.endTransmission(false);
  Wire.requestFrom(ADXL345_ADDR, 6);

  if (Wire.available() == 6) {
    x = Wire.read() | (Wire.read() << 8);
    y = Wire.read() | (Wire.read() << 8);
    z = Wire.read() | (Wire.read() << 8);
  }
}

void setup() {
  Serial.begin(115200);
  Wire.begin();

  writeRegister(0x2D, 0x08); // wake up ADXL345

  delay(1000);
  Serial.println("t_ms,x,y,z");

  startTime = millis();
}

void loop() {
  int16_t x, y, z;
  readXYZ(x, y, z);

  unsigned long t = millis() - startTime;

  Serial.print(t);
  Serial.print(",");
  Serial.print(x);
  Serial.print(",");
  Serial.print(y);
  Serial.print(",");
  Serial.println(z);

  delay(10); // about 100 Hz
}