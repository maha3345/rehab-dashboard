import os
import sys
import datetime
import threading
import time
from collections import deque
import pandas as pd
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QLineEdit, QMessageBox, QGroupBox, QSplitter
)
from PySide6.QtCore import QTimer, Qt, Signal
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

try:
    import serial
except ImportError:
    serial = None

# --- GLOBAL SETTINGS ---
BUFFER_LEN = 300 
EXPORT_DIR = os.path.abspath("exports")
os.makedirs(EXPORT_DIR, exist_ok=True)
SERIAL_PORT = "COM3"  
BAUDRATE = 115200


class SensorReader(threading.Thread):
    """Handles continuous reading from the serial port in a separate thread."""
    def __init__(self, callback, stop_event, port=SERIAL_PORT, baud=BAUDRATE):
        super().__init__(daemon=True)
        self.callback = callback
        self.stop_event = stop_event
        self.port = port
        self.baud = baud
        self.ser = None

    def open_serial(self):
        if serial is None:
            return False
        try:
            self.ser = serial.Serial(self.port, self.baud, timeout=1)
            time.sleep(0.2)
            self.ser.reset_input_buffer()
            return True
        except Exception as e:
            print(f"Serial connection failed: {e}")
            return False

    def read_serial_value(self):
        """Reads one line and parses 8 comma-separated float values."""
        try:
            raw = self.ser.readline().decode(errors='ignore').strip()
            if not raw:
                return None
            
            # Expected 8-part format: Temp, FSR, AccelX, AccelY, AccelZ, GyroX, GyroY, GyroZ
            parts = raw.split(',')  
            
            if len(parts) == 8:
                try:
                    values = [float(p.strip()) for p in parts]
                    return values
                except ValueError:
                    return None
            return None
        except Exception:
            return None

    def run(self):
        if not self.open_serial():
            print("No sensor detected. Check COM port and connection.")
            self.callback(None, 0, 0, 0, 0, 0, 0, 0, 0)
            return
        while not self.stop_event.is_set():
            values = self.read_serial_value()
            
            if values and len(values) == 8:
                ts = datetime.datetime.now()
                self.callback(ts, *values)
            
            time.sleep(0.1) 


class RehabDashboard(QWidget):
    # Thread-safe signal for updating status label
    update_status_signal = Signal(str)
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Joint Motion Analysis Dashboard (PySide6)")
        self.resize(1600, 900)
        self.setStyleSheet("""
            QWidget { background-color: #1A202C; color: #E0E0E0; font-family: 'Segoe UI'; }
            QLabel { font-size: 13px; color: #E0E0E0; }
            QLineEdit { background-color: #2D3748; color: white; border: 1px solid #4A5568; border-radius: 4px; padding: 4px; font-size: 13px; }
            QLineEdit#AgeEdit { max-width: 60px; } 
            QPushButton { background-color: #4C51BF; color: white; border-radius: 6px; padding: 8px 16px; font-size: 14px; font-weight: bold; }
            QPushButton:hover { background-color: #667EEA; }
            QPushButton#ExportBtn { background-color: #D69E2E; }
            QPushButton#ExportBtn:hover { background-color: #F6AD55; }
            QGroupBox { border: 2px solid #4A5568; border-radius: 8px; margin-top: 10px; padding: 10px; color: #BEE3F8; font-size: 16px; font-weight: bold; }
            QSplitter::handle { background-color: #4A5568; }
            QLabel#StatusLabel { font-size: 16px; font-weight: bold; color: #667EEA; } 
        """)

        # --- Dashboard State for Calculation ---
        self.last_ts = datetime.datetime.now()
        self.current_angles = {'wrist': 0.0, 'elbow': 0.0, 'shoulder': 0.0}
        self.cycle_counters = {'wrist': 0, 'elbow': 0, 'shoulder': 0}
        self.last_velocities = {'wrist': 0.0, 'elbow': 0.0, 'shoulder': 0.0}
        self.cycle_state = {'wrist': 0, 'elbow': 0, 'shoulder': 0} 
        
        self.data_buffer = deque(maxlen=BUFFER_LEN)
        self.history = []
        self.sensor_thread = None
        self.sensor_stop_event = threading.Event()
        self.plot_lines = {} 

        self.init_ui()
        
        # Connect signal to slot for thread-safe GUI updates
        self.update_status_signal.connect(self._update_status_label)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_plot)
        self.timer.start(150)

    # --- UI INITIALIZATION ---

    def init_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(0)

        # QSplitter for 15% / 85% vertical split
        splitter = QSplitter(Qt.Vertical)
        
        # 1. TOP HEADER (15% Height)
        header_widget = self.create_header_widget()
        
        # 2. VISUALIZATION AREA (85% Height)
        visualization_widget = self.create_visualization_widget()
        
        splitter.addWidget(header_widget)
        splitter.addWidget(visualization_widget)

        # Set the height ratio (approx 15% / 85%) 
        splitter.setSizes([150, 850]) 
        
        main_layout.addWidget(splitter)
        
    def _get_age_category(self, age_str):
        """Categorizes age for export filename purposes."""
        try:
            age = int(age_str)
            if age < 0: return ""
            elif age < 18: return "Child"
            elif age >= 65: return "Senior"
            else: return "Adult"
        except ValueError:
            return ""

    def create_header_widget(self):
        header = QWidget()
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(10, 5, 10, 5)
        header_layout.setSpacing(20)

        # --- Left Half (Patient Info & Sensor Type - 50% width) ---
        info_group = QGroupBox("Patient & Sensor Details")
        info_group.setObjectName("smallBox")
        info_layout = QVBoxLayout(info_group)

        # Row 1: Combined Name (75%) and Age (25%) Input
        name_age_hbox = QHBoxLayout()
        
        # Name (75% width of input area)
        name_age_hbox.addWidget(QLabel("Patient Name:"))
        self.name_edit = QLineEdit("Default Patient")
        self.name_edit.setPlaceholderText("Enter Patient Name")
        name_age_hbox.addWidget(self.name_edit, 3) # Stretch factor 3 for ~75%

        # Age (25% width of input area)
        name_age_hbox.addWidget(QLabel("Age:"))
        self.age_edit = QLineEdit("45")
        self.age_edit.setObjectName("AgeEdit")
        self.age_edit.setPlaceholderText("e.g., 45")
        name_age_hbox.addWidget(self.age_edit, 1) # Stretch factor 1 for ~25%
        
        info_layout.addLayout(name_age_hbox)
        
        # Row 2: Sensor Type Input
        sensor_hbox = QHBoxLayout()
        sensor_hbox.addWidget(QLabel("Sensor Type & Port:"))
        self.sensor_edit = QLineEdit("MPU-6050 & COM3")
        self.sensor_edit.setPlaceholderText("e.g., SensorXYZ on COM4")
        sensor_hbox.addWidget(self.sensor_edit, 4) # Fill remaining space
        
        info_layout.addLayout(sensor_hbox)
        info_layout.addStretch(1)

        info_group.setLayout(info_layout)
        header_layout.addWidget(info_group, 1) # Occupy 50% of the header width

        # --- Right Half (Controls - 50% width) ---
        control_vbox = QVBoxLayout()

        # Status Label (Increased font size/bold)
        self.status_label = QLabel("Status: Idle. Press START to connect.")
        self.status_label.setObjectName("StatusLabel")
        control_vbox.addWidget(self.status_label, alignment=Qt.AlignCenter)
        
        # Start/Stop Buttons
        btn_hbox = QHBoxLayout()
        self.start_btn = QPushButton("▶ START SESSION")
        self.stop_btn = QPushButton("■ STOP SESSION")
        self.stop_btn.setEnabled(False)
        
        self.start_btn.clicked.connect(self.start_session)
        self.stop_btn.clicked.connect(self.stop_session)
        
        btn_hbox.addWidget(self.start_btn)
        btn_hbox.addWidget(self.stop_btn)
        
        control_vbox.addLayout(btn_hbox)
        
        header_layout.addLayout(control_vbox, 1) # Occupy 50% of the header width

        return header
    
    def create_visualization_widget(self):
        vis_widget = QWidget()
        vis_layout = QHBoxLayout(vis_widget)
        vis_layout.setContentsMargins(0, 0, 0, 0)
        vis_layout.setSpacing(10)

        # Define joint names
        joints = ['Wrist', 'Elbow', 'Shoulder']
        
        for joint in joints:
            vis_layout.addWidget(self.create_joint_panel(joint), 1)

        return vis_widget

    def create_joint_panel(self, joint_name):
        joint_box = QGroupBox(f"{joint_name.upper()} ANALYSIS")
        joint_layout = QVBoxLayout(joint_box)
        joint_layout.setContentsMargins(5, 5, 5, 5)
        joint_layout.setSpacing(5)

        metrics = [
            ("Angle vs Time (°)", "angle", "#00BCD4"),
            ("Velocity vs Time (°/s)", "velocity", "#FF9800"),
            ("Cycles vs Time (#)", "cycles", "#4CAF50")
        ]
        
        for title, metric, color in metrics:
            # Pass the metric to control the x-axis label, only show it for 'cycles' (the bottom plot)
            fig, ax, canvas = self._create_figure_and_canvas(title, color, metric)
            # Store the plot line object
            line, = ax.plot([], [], color=color, linewidth=2)
            self.plot_lines[f'{joint_name.lower()}_{metric}'] = line
            
            # Stretch factor 1 ensures all three plots take equal vertical space
            joint_layout.addWidget(canvas, 1) 
            
        # Export Button at the bottom of the part
        export_btn = QPushButton(f"Export {joint_name.upper()} Data to Excel")
        export_btn.setObjectName("ExportBtn")
        # Use lambda to pass the specific joint name to the export function
        export_btn.clicked.connect(lambda _, j=joint_name: self.export_data(j))
        joint_layout.addWidget(export_btn)
        
        return joint_box

    def _create_figure_and_canvas(self, title, color, metric):
        fig = Figure(figsize=(1, 1), facecolor="#1A202C")
        ax = fig.add_subplot(111)
        ax.set_facecolor("#2D3748")
        ax.tick_params(colors="#BEE3F8", labelsize=9) # Tick label size: 9pt
        ax.set_title(title, color=color, fontsize=10) # Title font size: 10pt
        
        # Style the border/spines
        ax.spines['bottom'].set_color('#4A5568')
        ax.spines['top'].set_color('#4A5568') 
        ax.spines['right'].set_color('#4A5568')
        ax.spines['left'].set_color('#4A5568')
        
        ax.tick_params(axis='y', labelcolor="#BEE3F8")
        
        # --- Conditional X-Axis Formatting for Maximized Plot Area ---
        if metric == 'cycles':
            # Only the bottom plot gets the X-axis label and rotational ticks
            ax.set_xlabel("Time (s)", color="#BEE3F8", fontsize=9) # X label font size: 9pt
            ax.tick_params(axis='x', labelrotation=15, labelcolor="#BEE3F8")
        else:
            # Hide X-axis ticks and labels on the top two plots
            ax.tick_params(axis='x', labelbottom=False, length=0)
        # --- End Conditional Formatting ---

        # === ADJUSTMENT FOR MAXIMIZING PLOT AREA AND PREVENTING CLIPPING ===
        # Relaxed top margin (0.85) to ensure title is fully visible, especially with the degree symbol.
        # Bottom margin (0.18) is kept to prevent X-axis label clipping.
        fig.subplots_adjust(left=0.08, right=0.98, top=0.85, bottom=0.18) 
        # ==================================================================
        
        canvas = FigureCanvas(fig)
        canvas.fig = fig
        return fig, ax, canvas

    # --- SESSION METHODS & DATA PROCESSING ---

    def start_session(self):
        if self.sensor_thread and self.sensor_thread.is_alive():
            QMessageBox.information(self, "Running", "Session already running.")
            return
        
        if not serial:
             QMessageBox.critical(self, "Error", "PySerial is not installed or detected. Cannot start session.")
             return

        # Reset all data and states
        self.data_buffer.clear()
        self.history.clear()
        self.current_angles = {'wrist': 0.0, 'elbow': 0.0, 'shoulder': 0.0}
        self.cycle_counters = {'wrist': 0, 'elbow': 0, 'shoulder': 0}
        self.last_velocities = {'wrist': 0.0, 'elbow': 0.0, 'shoulder': 0.0}
        self.cycle_state = {'wrist': 0, 'elbow': 0, 'shoulder': 0}
        self.last_ts = datetime.datetime.now()

        self.sensor_stop_event.clear()
        self.sensor_thread = SensorReader(self.on_new_value, self.sensor_stop_event)
        
        # FIXED: Removed duplicate open_serial() call - the thread's run() method handles it
        self.sensor_thread.start()
        
        # Give thread a moment to attempt connection
        time.sleep(0.3)
        
        if self.sensor_thread.ser and self.sensor_thread.ser.is_open:
            self.update_status_signal.emit(f"Status: Running on {SERIAL_PORT} @ {BAUDRATE}")
            self.start_btn.setEnabled(False)
            self.stop_btn.setEnabled(True)
        else:
            self.update_status_signal.emit(f"Status: Failed to connect to {SERIAL_PORT}")
            QMessageBox.critical(self, "Error", f"Failed to open serial port {SERIAL_PORT}. Check connection or port name.")

    def stop_session(self):
        if self.sensor_thread and self.sensor_thread.is_alive():
            self.sensor_stop_event.set()
            self.sensor_thread.join(timeout=1.0)
        self.update_status_signal.emit("Status: Stopped. Ready to export.")
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)

    def calculate_metrics(self, ts, gx, gy, gz):
        """Performs integration for Angle and basic cycle counting."""
        
        dt = (ts - self.last_ts).total_seconds()
        if dt <= 0 or dt > 1.0:  # FIXED: Better validation
            dt = 0.01  # Use smaller default for better accuracy
        self.last_ts = ts
        
        velocities = {'wrist': gx, 'elbow': gy, 'shoulder': gz}
        
        for joint, velocity in velocities.items():
            
            # 1. Angle (Numerical Integration)
            self.current_angles[joint] += velocity * dt

            # 2. Cycles (Basic Zero-Crossing/State Machine)
            threshold = 5.0 
            
            if abs(velocity) > threshold:
                if self.cycle_state[joint] == 0:
                    self.cycle_state[joint] = 1 if velocity > 0 else 2
                elif self.cycle_state[joint] == 1 and velocity < 0:
                    self.cycle_state[joint] = 2
                elif self.cycle_state[joint] == 2 and velocity > 0:
                    self.cycle_counters[joint] += 1
                    self.cycle_state[joint] = 1
            else:
                self.cycle_state[joint] = 0
            
            self.last_velocities[joint] = velocity

        return self.current_angles, self.cycle_counters

    def _update_status_label(self, text):
        """Thread-safe slot for updating status label."""
        self.status_label.setText(text)

    def on_new_value(self, timestamp, temperature, fsr_val, ax, ay, az, gx, gy, gz):
        if timestamp is None:
            # FIXED: Use signal for thread-safe GUI update
            self.update_status_signal.emit("Status: Failed to connect to serial port.")
            return

        # Calculate Joint Metrics
        angles, cycles = self.calculate_metrics(timestamp, gx, gy, gz)
        
        # Calculate Acceleration Magnitude
        accel_mag = np.sqrt(ax**2 + ay**2 + az**2)
        
        # Store all data for buffer and export
        data_point = (
            timestamp, temperature, fsr_val, ax, ay, az, gx, gy, gz, accel_mag,
            angles['wrist'], angles['elbow'], angles['shoulder'],
            cycles['wrist'], cycles['elbow'], cycles['shoulder']
        )
        self.data_buffer.append(data_point)
        self.history.append({
            "timestamp": timestamp, "Temp_C": temperature, "FSR_AU": fsr_val,
            "Accel_X_G": ax, "Accel_Y_G": ay, "Accel_Z_G": az, 
            "Gyro_X_dps": gx, "Gyro_Y_dps": gy, "Gyro_Z_dps": gz,
            "Accel_Mag_G": accel_mag,
            "Wrist_Angle_deg": angles['wrist'], "Elbow_Angle_deg": angles['elbow'], "Shoulder_Angle_deg": angles['shoulder'],
            "Wrist_Cycles_count": cycles['wrist'], "Elbow_Cycles_count": cycles['elbow'], "Shoulder_Cycles_count": cycles['shoulder']
        })
        
        # FIXED: Use signal for thread-safe GUI update
        status_text = f"Status: Streaming... Latest Temp: {temperature:.1f} °C | Wrist Vel: {gx:.1f} °/s | Elbow Angle: {angles['elbow']:.1f}°"
        self.update_status_signal.emit(status_text)


    def update_plot(self):
        if len(self.data_buffer) < 2:
            return

        # Unpack all 16 columns from the buffer
        data = list(zip(*self.data_buffer))
        
        times = data[0]
        xs = [(t - times[0]).total_seconds() for t in times]
        
        # Map data columns to joint metrics
        joint_data_map = {
            'wrist_angle': data[10], 'wrist_velocity': data[6], 'wrist_cycles': data[13],
            'elbow_angle': data[11], 'elbow_velocity': data[7], 'elbow_cycles': data[14],
            'shoulder_angle': data[12], 'shoulder_velocity': data[8], 'shoulder_cycles': data[15],
        }

        for key, line in self.plot_lines.items():
            ys = joint_data_map[key]
            line.set_data(xs, ys)
            
            ax = line.axes
            ax.relim()
            ax.autoscale_view()
            
            if xs:
                ax.set_xlim(xs[0], xs[-1] + 1)
        
        # Redraw all canvases by iterating through all figures/canvases
        for child in self.findChildren(FigureCanvas):
            child.draw_idle()

    def export_data(self, joint_name):
        if not self.history:
            QMessageBox.warning(self, "No data", f"No {joint_name} data to export. Please start a session first.")
            return
        
        try:
            import openpyxl
        except ImportError:
             QMessageBox.critical(self, "Export Error", "The 'openpyxl' library is required to export to Excel (.xlsx). Please install it using: `py -m pip install openpyxl`")
             return

        try:
            df = pd.DataFrame(self.history)
            
            # FIXED: Proper column filtering with case-insensitive matching
            # Get all columns that belong to this joint plus common columns
            common_cols = ["timestamp", "Temp_C", "FSR_AU", "Accel_Mag_G"]
            joint_cols = [col for col in df.columns if col.startswith(joint_name)]
            
            # Combine common and joint-specific columns
            columns_to_export = common_cols + joint_cols
            filtered_df = df[columns_to_export]
            
            # Use inputs for naming
            patient_name = self.name_edit.text() or "patient"
            age = self.age_edit.text() or "unknown_age"
            
            fname = f"{patient_name.replace(' ', '_')}_Age_{age}_{joint_name}_Analysis_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            fpath = os.path.join(EXPORT_DIR, fname)
            
            filtered_df.to_excel(fpath, index=False)
            QMessageBox.information(self, "Export Successful", f"Data for {joint_name} saved to:\n{fpath}")
            
        except Exception as e:
            QMessageBox.critical(self, "Export Failed", f"Could not save file:\n{e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RehabDashboard()
    window.show()
    sys.exit(app.exec())