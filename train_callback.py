import tensorflow as tf
import queue

log_queue = queue.Queue()

class StreamLogger(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        log_queue.put(f"🚀 Epoch {epoch+1}/{self.params['epochs']} starting...")

    def on_epoch_end(self, epoch, logs=None):
        acc = logs.get('accuracy', 0)
        loss = logs.get('loss', 0)
        val_acc = logs.get('val_accuracy', 0)
        val_loss = logs.get('val_loss', 0)
        log_queue.put(f"✅ Epoch {epoch+1} - acc: {acc:.4f}, loss: {loss:.4f}, val_acc: {val_acc:.4f}, val_loss: {val_loss:.4f}")
