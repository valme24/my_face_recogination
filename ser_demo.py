import serial
import serial.tools.list_ports

# Scan for available serial ports
ports = list(serial.tools.list_ports.comports())
if not ports:
    print("No serial ports found.")
else:
    # Use the first available port
    port = ports[0].device
    print(f"Connecting to {port}")

    # Configure the serial port
    ser = serial.Serial(port, 9600)  # Adjust baud rate if needed

    # Write the character 'a' to the serial port
    ser.write(b'a')
    print("Data sent to the serial port.")

    # Close the serial port
    ser.close()
    print("Serial port closed.")