import sys
import threading
import os
import logging
from pathlib import Path

from PySide6 import QtWidgets, QtCore, QtGui
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from . import modes, mediapipe_processor


class TrainingPlot(FigureCanvas):
    def __init__(self, parent=None, width=5, height=3, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = fig.add_subplot(111)
        super().__init__(fig)

    def plot_history(self, history):
        self.ax.cla()
        if hasattr(history, 'history'):
            h = history.history
            if 'loss' in h:
                self.ax.plot(h['loss'], label='loss')
            if 'val_loss' in h:
                self.ax.plot(h['val_loss'], label='val_loss')
            if 'accuracy' in h:
                self.ax.plot(h['accuracy'], label='acc')
            if 'val_accuracy' in h:
                self.ax.plot(h['val_accuracy'], label='val_acc')
            self.ax.legend()
        self.draw()



class QTextEditLogger(logging.Handler):
    def __init__(self, widget):
        super().__init__()
        self.widget = widget
    def emit(self, record):
        msg = self.format(record)
        # Append to QTextEdit in GUI thread
        def append():
            self.widget.append(msg)
        QtCore.QTimer.singleShot(0, append)

class TrainerGUI(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Entrenador de Modelos')
        self.resize(900, 600)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QVBoxLayout(central)


        tabs = QtWidgets.QTabWidget()
        layout.addWidget(tabs)

        # Pestaña: Entrenamiento (log de entrenamiento)
        tab_train = QtWidgets.QWidget()
        train_layout = QtWidgets.QVBoxLayout(tab_train)
        self.log = QtWidgets.QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(120)
        train_layout.addWidget(self.log)
        tabs.addTab(tab_train, 'Entrenamiento')

        # Pestaña LOG para todo el logging/debug
        self.log_debug = QtWidgets.QTextEdit()
        self.log_debug.setReadOnly(True)
        log_tab = QtWidgets.QWidget()
        log_layout = QtWidgets.QVBoxLayout(log_tab)
        log_layout.addWidget(self.log_debug)
        tabs.addTab(log_tab, 'LOG')

        # Redirigir logging a la pestaña LOG
        logger = logging.getLogger()
        handler = QTextEditLogger(self.log_debug)
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        if not any(isinstance(h, QTextEditLogger) for h in logger.handlers):
            logger.addHandler(handler)
        logger.setLevel(logging.INFO)

        # Controles generales: epochs / batch / progress
        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel('Epochs:'))
        self.spin_epochs = QtWidgets.QSpinBox()
        self.spin_epochs.setRange(1, 1000)
        self.spin_epochs.setValue(10)
        controls.addWidget(self.spin_epochs)
        controls.addWidget(QtWidgets.QLabel('Batch size:'))
        self.spin_batch = QtWidgets.QSpinBox()
        self.spin_batch.setRange(1, 1024)
        self.spin_batch.setValue(32)
        controls.addWidget(self.spin_batch)
        controls.addStretch()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setMinimum(0)
        self.progress.setValue(0)
        self.progress.setMaximum(1)
        self.progress.setTextVisible(True)
        controls.addWidget(self.progress)
        # Cancel button
        self.btn_cancel = QtWidgets.QPushButton('Cancelar')
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)
        controls.addWidget(self.btn_cancel)
        layout.addLayout(controls)

        # Pestaña: CNN simple
        tab1 = QtWidgets.QWidget()
        t1l = QtWidgets.QFormLayout(tab1)
        self.s_burned = QtWidgets.QLineEdit()
        self.s_healthy = QtWidgets.QLineEdit()
        t1l.addRow('Carpeta quemadas:', self.s_burned)
        btn_b1 = QtWidgets.QPushButton('Buscar...')
        btn_b1.clicked.connect(lambda: self.browse_folder(self.s_burned))
        t1l.addRow('', btn_b1)
        t1l.addRow('Carpeta sanas:', self.s_healthy)
        btn_b2 = QtWidgets.QPushButton('Buscar...')
        btn_b2.clicked.connect(lambda: self.browse_folder(self.s_healthy))
        t1l.addRow('', btn_b2)
        btn1 = QtWidgets.QPushButton('Iniciar CNN simple')
        btn1.clicked.connect(self.start_simple_cnn)
        t1l.addRow(btn1)
        tabs.addTab(tab1, 'CNN simple')

        # Pestaña: Transfer Learning
        tab2 = QtWidgets.QWidget()
        t2l = QtWidgets.QFormLayout(tab2)
        self.t_burned = QtWidgets.QLineEdit()
        self.t_healthy = QtWidgets.QLineEdit()
        self.t_finetune = QtWidgets.QCheckBox('Habilitar fine-tuning')
        t2l.addRow('Carpeta quemadas:', self.t_burned)
        btn_tb1 = QtWidgets.QPushButton('Buscar...')
        btn_tb1.clicked.connect(lambda: self.browse_folder(self.t_burned))
        t2l.addRow('', btn_tb1)
        t2l.addRow('Carpeta sanas:', self.t_healthy)
        btn_tb2 = QtWidgets.QPushButton('Buscar...')
        btn_tb2.clicked.connect(lambda: self.browse_folder(self.t_healthy))
        t2l.addRow('', btn_tb2)
        t2l.addRow(self.t_finetune)
        btn2 = QtWidgets.QPushButton('Iniciar Transfer Learning')
        btn2.clicked.connect(self.start_transfer)
        t2l.addRow(btn2)
        tabs.addTab(tab2, 'Transferencia (MobileNet)')

        # Pestaña: MediaPipe
        tab3 = QtWidgets.QWidget()
        t3l = QtWidgets.QFormLayout(tab3)
        self.mp_base = QtWidgets.QLineEdit()
        t3l.addRow('Carpeta base (contiene subcarpetas etiquetadas):', self.mp_base)
        btn_mp_b = QtWidgets.QPushButton('Buscar...')
        btn_mp_b.clicked.connect(lambda: self.browse_folder(self.mp_base))
        t3l.addRow('', btn_mp_b)
        btn_extract = QtWidgets.QPushButton('Extraer keypoints a CSV')
        btn_extract.clicked.connect(self.extract_keypoints)
        t3l.addRow(btn_extract)
        btn_train_csv = QtWidgets.QPushButton('Entrenar desde CSV')
        btn_train_csv.clicked.connect(self.train_from_csv)
        t3l.addRow(btn_train_csv)
        tabs.addTab(tab3, 'Keypoints (MediaPipe)')

        # Área de gráfico
        self.plot = TrainingPlot(self, width=8, height=3)
        layout.addWidget(self.plot)

        # historial de métricas para ploteo en tiempo real
        self.metrics_history = { 'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': [] }
        self._current_epochs = 0


        # Caja de logs (para mensajes de entrenamiento)
        self.log = QtWidgets.QTextEdit()
        self.log.setReadOnly(True)
        self.log.setFixedHeight(120)

        # Pestaña LOG para todo el logging/debug
        self.log_debug = QtWidgets.QTextEdit()
        self.log_debug.setReadOnly(True)
        log_tab = QtWidgets.QWidget()
        log_layout = QtWidgets.QVBoxLayout(log_tab)
        log_layout.addWidget(self.log_debug)
        tabs.addTab(log_tab, 'LOG')

        # Redirigir logging a la pestaña LOG
        logger = logging.getLogger()
        handler = QTextEditLogger(self.log_debug)
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

        # Guardado de modelo
        save_row = QtWidgets.QHBoxLayout()
        self.save_path = QtWidgets.QLineEdit()
        btn_save_b = QtWidgets.QPushButton('Buscar...')
        btn_save_b.clicked.connect(lambda: self.browse_save_model())
        save_row.addWidget(QtWidgets.QLabel('Ruta para guardar modelo:'))
        save_row.addWidget(self.save_path)
        save_row.addWidget(btn_save_b)
        layout.addLayout(save_row)

        # Estado
        self.status = QtWidgets.QLabel('Listo')
        layout.addWidget(self.status)

    def _run_in_thread(self, fn, *args, **kwargs):
        # create a stop event accessible by the UI to request cancellation
        stop_event = threading.Event()
        kwargs['stop_event'] = stop_event
        # keep reference so cancel button can signal it
        self._active_stop_event = stop_event

        def worker():
            try:
                QtCore.QTimer.singleShot(0, lambda: self.status.setText('Ejecutando...'))
                self._log('Iniciando tarea...')

                # inject on_epoch_end callback if supported
                def on_epoch(epoch, logs):
                    # called from background thread by Keras callback
                    # forward to UI thread using a safe singleShot lambda
                    try:
                        QtCore.QTimer.singleShot(0, lambda e=epoch, l=logs: self._on_epoch_ui(e, l))
                    except Exception:
                        # fallback: ignore to avoid crashing training thread
                        pass

                kwargs['on_epoch_end'] = on_epoch

                # also inject epochs and batch_size from UI if function expects them
                if 'epochs' not in kwargs and hasattr(self, 'spin_epochs'):
                    kwargs['epochs'] = int(self.spin_epochs.value())
                if 'batch_size' not in kwargs and hasattr(self, 'spin_batch'):
                    kwargs['batch_size'] = int(self.spin_batch.value())

                # prepare progress and metric storage
                try:
                    ep = int(kwargs.get('epochs', self.spin_epochs.value()))
                except Exception:
                    ep = 1
                # queue reset_metrics to UI thread
                QtCore.QTimer.singleShot(0, lambda e=ep: self.reset_metrics(e))

                result = fn(*args, **kwargs)

                # if result is (model, history)
                if isinstance(result, tuple) and len(result) >= 2:
                    model, history = result[:2]
                    # Guardar modelo si hay ruta
                    save_to = self.save_path.text().strip()
                    if save_to:
                        try:
                            model.save(save_to)
                            self._log(f'Modelo guardado en: {save_to}')
                        except Exception as e:
                            self._log(f'Error guardando modelo: {e}')
                    QtCore.QTimer.singleShot(0, lambda: self.update_plot(history))
            except Exception as e:
                QtCore.QTimer.singleShot(0, lambda: self.show_error(str(e)))
                self._log(f'Error: {e}')
            finally:
                # clear active stop event and reset UI controls
                self._active_stop_event = None
                QtCore.QTimer.singleShot(0, lambda: self.set_status_ready())
                QtCore.QTimer.singleShot(0, lambda: self.set_cancel_enabled(False))

        # enable cancel button on UI before starting
        QtCore.QTimer.singleShot(0, lambda: self.set_cancel_enabled(True))
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

    @QtCore.Slot(object)
    def update_plot(self, history):
        self.plot.plot_history(history)
        self.plot.draw()
        self._log('Entrenamiento completado. Gráfica actualizada.')

    @QtCore.Slot(int, object)
    def _on_epoch_ui(self, epoch, logs):
        # Acumula métricas y actualiza la gráfica y barra de progreso
        if logs is None:
            logs = {}
        for key in ['loss', 'val_loss', 'accuracy', 'val_accuracy']:
            self.metrics_history.setdefault(key, [])
            val = logs.get(key)
            try:
                self.metrics_history[key].append(float(val))
            except Exception:
                self.metrics_history[key].append(None)

        self.progress.setValue(epoch+1)

        # Redibuja la gráfica y loguea los datos usando logging y en el log de la GUI
        self.plot.ax.cla()
        colors = {'loss':'tab:blue', 'val_loss':'tab:orange', 'accuracy':'tab:green', 'val_accuracy':'tab:red'}
        debug_lines = []
        for key, series in self.metrics_history.items():
            xs = list(range(1, len(series)+1))
            ys = [v for v in series if v is not None]
            logging.info(f"[DEBUG] Plotting {key}: xs={xs}, series={series}")
            debug_lines.append(f"{key}: xs={xs}, series={series}")
            if ys:
                self.plot.ax.plot(xs, series[:len(xs)], label=key, color=colors.get(key))
        self.plot.ax.set_xlabel('Epoch')
        self.plot.ax.set_ylabel('Valor')
        self.plot.ax.legend()
        self.plot.draw()
        # También muestra un resumen en el log de la GUI
        self._log("[DEBUG] " + " | ".join(debug_lines))

    @QtCore.Slot(int)
    def reset_metrics(self, epochs: int):
        # reset storage for a new training run
        self.metrics_history = { 'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': [] }
        self.progress.setMaximum(max(1, int(epochs)))
        self.progress.setValue(0)

    @QtCore.Slot(str)
    def show_error(self, msg):
        QtWidgets.QMessageBox.critical(self, 'Error', msg)
        self._log(f'Error mostrado: {msg}')
    @QtCore.Slot()
    def set_status_ready(self):
        self.status.setText('Listo')
        self._log('Estado: Listo')

    @QtCore.Slot(bool)
    def set_cancel_enabled(self, enabled: bool):
        """Enable/disable the cancel button from any thread via queued call."""
        self.btn_cancel.setEnabled(bool(enabled))

    def _on_cancel_clicked(self):
        """Called when user clicks cancel - signal the running training to stop."""
        ev = getattr(self, '_active_stop_event', None)
        if ev is not None:
            ev.set()
            self._log('Cancel requested por el usuario.')
        # disable button to avoid repeated clicks
        try:
            self.btn_cancel.setEnabled(False)
        except Exception:
            pass

    def _log(self, msg: str):
        self.log.append(msg)
        # También lo mandamos al logger para que salga en la pestaña LOG
        logging.info(msg)

    def start_simple_cnn(self):
        b = self.s_burned.text().strip()
        h = self.s_healthy.text().strip()
        if not b or not h:
            self.show_error('Por favor proporciona ambas carpetas')
            return
        self._run_in_thread(modes.train_simple_cnn, b, h)

    def start_transfer(self):
        b = self.t_burned.text().strip()
        h = self.t_healthy.text().strip()
        fine = self.t_finetune.isChecked()
        if not b or not h:
            self.show_error('Por favor proporciona ambas carpetas')
            return
        self._run_in_thread(modes.train_transfer_mobilenet, b, h, 10, 32, fine)

    def extract_keypoints(self):
        base = self.mp_base.text().strip()
        if not base:
            self.show_error('Por favor proporciona la carpeta base')
            return
        # Expect subfolders named and labeled externally; for example SI-RCP and NO-RCP
        folders = {name: 1 if 'SI' in name.upper() or 'SI-' in name.upper() else 0 for name in os.listdir(base)}
        # map only directories
        folders = {name: label for name, label in folders.items() if (Path(base)/name).is_dir()}
        self._run_in_thread(mediapipe_processor.extract_pose_keypoints_to_csv, base, folders)

    def train_from_csv(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Seleccionar CSV de keypoints', '', 'CSV Files (*.csv)')
        if not path:
            return
        self._run_in_thread(modes.train_from_keypoints_csv, path)

    def browse_folder(self, line_edit: QtWidgets.QLineEdit):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, 'Seleccionar carpeta')
        if folder:
            line_edit.setText(folder)

    def browse_save_model(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Guardar modelo como', '', 'HDF5 (*.h5);;Keras (*.keras);;SavedModel (folder)')
        if path:
            self.save_path.setText(path)

# Lanzador de la app Qt
if __name__ == "__main__":
    import sys
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication(sys.argv)
    window = TrainerGUI()
    window.show()
    sys.exit(app.exec())

