import serial
from datetime import datetime

PORT = "COM3"       # change this
BAUD = 115200
OUTPUT_FILE = fr"C:\Projects\Run_Form\CSV\run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

ser = serial.Serial(PORT, BAUD, timeout=1)

print(f"Connected to {PORT} at {BAUD} baud")
print(f"Saving to {OUTPUT_FILE}")
print("Press Ctrl+C to stop.\n")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if line:
                print(line)
                f.write(line + "\n")
                f.flush()
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        ser.close()
        print("Serial port closed.")