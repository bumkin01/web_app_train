import os
import io
import matplotlib
matplotlib.use('Agg')  # ป้องกัน GUI error
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.callbacks import EarlyStopping
from train_callback import StreamLogger, log_queue

def train_model(dataset_path, model_name='ResNet50', img_size=128,
                batch_size=32, num_epochs=5, freeze_layer=0, callbacks=None):

    # โหลด dataset
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="training",
        seed=42,
        image_size=(img_size, img_size),
        batch_size=batch_size
    )

    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        dataset_path,
        validation_split=0.2,
        subset="validation",
        seed=42,
        image_size=(img_size, img_size),
        batch_size=batch_size
    )

    def count_files(path):
        return sum([len(files) for _, _, files in os.walk(path)])

    total_files = count_files(dataset_path)
    num_train_files = int(total_files * 0.8)
    num_val_files = total_files - num_train_files
    n_classes = len(train_ds.class_names)

    log_queue.put(f"Found {total_files} files belonging to {n_classes} classes.")
    log_queue.put(f"Using {num_train_files} files for training.")
    log_queue.put(f"Using {num_val_files} files for validation.")
    log_queue.put("✅ Dataset loaded successfully!")

    # Backbone
    base_model = ResNet50V2(include_top=False, weights='imagenet', input_shape=(img_size, img_size, 3))
    base_model.trainable = False if freeze_layer > 0 else True

    # สร้างโมเดล
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(128, activation='relu'),
        Dropout(0.2),
        Dense(128, activation='relu'),
        Dropout(0.2),
        Dense(n_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # รวม callback ทั้งหมด
    default_callbacks = [StreamLogger(), EarlyStopping(patience=3, restore_best_weights=True)]
    callbacks = callbacks + default_callbacks if callbacks else default_callbacks

    # เทรน
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=num_epochs,
        callbacks=callbacks
    )

    # บันทึกโมเดล
    os.makedirs('models', exist_ok=True)
    model_path = os.path.join('models', f"{model_name}_full.h5")
    model.save(model_path)
    log_queue.put(f"✅ Model saved at {model_path}")

    # วาดกราฟ Accuracy/Loss
    os.makedirs('static', exist_ok=True)
    graph_path = os.path.join('static', f"{model_name}_acc_loss.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    # --- Loss Curve ---
    ax[0].plot(history.history['loss'], label='Train Loss')
    ax[0].plot(history.history['val_loss'], label='Val Loss')
    ax[0].set_title('Loss Curve')
    ax[0].set_xlabel('Epoch')
    ax[0].set_ylabel('Loss')
    ax[0].legend()
    ax[0].grid(True)

    # --- Accuracy Curve ---
    ax[1].plot(history.history['accuracy'], label='Train Acc')
    ax[1].plot(history.history['val_accuracy'], label='Val Acc')
    ax[1].set_title('Accuracy Curve')
    ax[1].set_xlabel('Epoch')
    ax[1].set_ylabel('Accuracy')
    ax[1].legend()
    ax[1].grid(True)

    # --- สรุปผลสุดท้าย ---
    final_train_acc = history.history['accuracy'][-1] * 100
    final_val_acc = history.history['val_accuracy'][-1] * 100
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]

    summary_text = (
        f"Final Train Acc: {final_train_acc:.2f}% | "
        f"Val Acc: {final_val_acc:.2f}% | "
        f"Train Loss: {final_train_loss:.2f} | "
        f"Val Loss: {final_val_loss:.2f}"
    )

    # แสดงสรุปด้านบนกราฟ
    fig.suptitle(summary_text, fontsize=12, fontweight='bold', color='darkblue')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(graph_path)
    plt.close(fig)

    return graph_path, model_path
