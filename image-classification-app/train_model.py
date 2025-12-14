# train_model_cpu_optimized.py
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV3Small
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt
import datetime
import platform

# Configuration for CPU optimization
CATEGORIES = ['Humans_People', 'Animals', 'Food', 'Places_Landscapes', 'Vehicles']
IMAGE_SIZE = (128, 128)  # Reduced for faster training
BATCH_SIZE = 16  # Balanced for CPU
EPOCHS = 8  # Further reduced for faster training
TRAIN_DIR = 'dataset/train'
VAL_DIR = 'dataset/validation'
TEST_DIR = 'dataset/test'
MODEL_PATH = 'models'

# Safe multiprocessing settings for Windows
USE_MULTIPROCESSING = False  # Always disabled for stability
WORKERS = 0  # No workers for CPU training

# Create necessary directories
os.makedirs(MODEL_PATH, exist_ok=True)

def create_model():
    """Create a CPU-optimized model - using alpha=0.75 which is compatible with imagenet weights"""
    base_model = MobileNetV3Small(
        weights='imagenet',
        include_top=False,
        input_shape=(*IMAGE_SIZE, 3),
        alpha=0.75  # Valid value for imagenet weights
    )
    
    # Very simplified top layers for speed
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(32, activation='relu')(x)  # Even smaller dense layer
    x = Dropout(0.2)(x)
    predictions = Dense(len(CATEGORIES), activation='softmax')(x)
    
    # Create the final model
    model = Model(inputs=base_model.input, outputs=predictions)
    
    # Freeze base model layers to speed up training
    for layer in base_model.layers:
        layer.trainable = False
    
    # Compile with simple SGD optimizer - often faster on CPU than Adam
    optimizer = tf.keras.optimizers.SGD(learning_rate=0.01, momentum=0.9)
    
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model, base_model

def setup_data_generators():
    """Minimal data generators for CPU training"""
    # Minimal augmentation for CPU speed
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        horizontal_flip=True,  # Just horizontal flip for minimal CPU load
    )
    
    # Just rescaling for validation and testing
    val_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Create generators with settings for CPU
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CATEGORIES,
        shuffle=True
    )
    
    validation_generator = val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CATEGORIES,
        shuffle=False
    )
    
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CATEGORIES,
        shuffle=False
    )
    
    return train_generator, validation_generator, test_generator

def train_unified_model(model, train_generator, val_generator):
    """Train the model with CPU-optimized settings"""
    # Setup performance monitoring
    start_time = datetime.datetime.now()
    
    # Simple callbacks that don't add overhead
    checkpoint = ModelCheckpoint(
        os.path.join(MODEL_PATH, 'best_model.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=2,  # Quick stopping for fast training
        restore_best_weights=True,
        verbose=1
    )
    
    # Train with simplified approach for CPU
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=[checkpoint, early_stop],
        verbose=1,
        workers=WORKERS,
        use_multiprocessing=USE_MULTIPROCESSING
    )
    
    # Report training time
    end_time = datetime.datetime.now()
    training_time = end_time - start_time
    print(f"Training completed in: {training_time}")
    
    return history

def fine_tune_model(model, base_model, train_generator, val_generator):
    """Minimal fine-tuning optimized for CPU"""
    # Unfreeze just the very last layers of the base model
    for layer in base_model.layers[-3:]:  # Only last 3 layers
        layer.trainable = True
    
    # Use SGD with lower learning rate for fine-tuning
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=0.001, momentum=0.9),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Minimal callbacks
    checkpoint = ModelCheckpoint(
        os.path.join(MODEL_PATH, 'fine_tuned_model.h5'),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    # Ultra short fine-tuning phase
    fine_tune_history = model.fit(
        train_generator,
        epochs=2,  # Just 2 epochs for fine-tuning on CPU
        validation_data=val_generator,
        callbacks=[checkpoint],
        workers=WORKERS,
        use_multiprocessing=USE_MULTIPROCESSING
    )
    
    return fine_tune_history

def evaluate_model(model, test_generator):
    """Evaluate the model quickly"""
    print("Evaluating model...")
    results = model.evaluate(
        test_generator,
        workers=WORKERS,
        use_multiprocessing=USE_MULTIPROCESSING,
        verbose=1
    )
    print(f"Test Loss: {results[0]:.4f}")
    print(f"Test Accuracy: {results[1]:.4f}")
    
    # Save only the model we need
    model.save(os.path.join(MODEL_PATH, 'final_model.h5'))
    print(f"Model saved to {os.path.join(MODEL_PATH, 'final_model.h5')}")
    
    # Create TFLite model with optimizations for CPU
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    try:
        tflite_model = converter.convert()
        with open(os.path.join(MODEL_PATH, 'model.tflite'), 'wb') as f:
            f.write(tflite_model)
        print(f"TFLite model saved to {os.path.join(MODEL_PATH, 'model.tflite')}")
    except Exception as e:
        print(f"TFLite conversion failed: {e}")
    
    return results

def plot_training_history(history, fine_tune_history=None):
    """Minimal plotting function"""
    plt.figure(figsize=(8, 4))
    
    # Just plot accuracy
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='lower right')
    
    plt.savefig(os.path.join(MODEL_PATH, 'training_history.png'))
    plt.close()  # Close the plot to free memory

def enable_cpu_optimizations():
    """Configure TensorFlow for CPU-only operation"""
    print("Configuring for CPU training...")
    
    # Disable GPU memory allocation completely to ensure CPU-only
    try:
        tf.config.set_visible_devices([], 'GPU')
        print("GPU disabled for training")
    except:
        print("No GPU to disable")
    
    # Disable mixed precision which isn't useful on CPU
    try:
        tf.keras.mixed_precision.set_global_policy('float32')
        print("Using float32 precision (optimal for CPU)")
    except Exception as e:
        print(f"Precision setting error: {e}")
    
    # Try to enable graph optimization for CPU
    try:
        # For older TF versions
        tf.config.optimizer.set_jit(False)  # Disable XLA for CPU
        print("JIT compilation disabled (better for CPU)")
    except:
        print("JIT configuration not available")
    
    # Set inter/intra parallelism for CPU
    try:
        tf.config.threading.set_inter_op_parallelism_threads(2)
        tf.config.threading.set_intra_op_parallelism_threads(4)
        print("Threading configured for CPU performance")
    except:
        print("Threading configuration not available")

def main():
    # Apply CPU-specific optimizations
    enable_cpu_optimizations()
    
    # Print system info
    print(f"Running on {platform.system()} platform")
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Using multiprocessing: {USE_MULTIPROCESSING}, Workers: {WORKERS}")
    
    # Check if datasets exist
    if not all(os.path.exists(path) for path in [TRAIN_DIR, VAL_DIR, TEST_DIR]):
        print("Dataset directories not found. Please create dataset structure first.")
        return
    
    # Create model
    model, base_model = create_model()
    print("Model created successfully!")
    print(f"Model has {model.count_params():,} parameters")
    
    # Create data generators
    train_generator, validation_generator, test_generator = setup_data_generators()
    print(f"Found {train_generator.samples} training images")
    print(f"Found {validation_generator.samples} validation images")
    print(f"Found {test_generator.samples} test images")
    
    # Training phase
    print("Starting CPU-optimized training...")
    history = train_unified_model(model, train_generator, validation_generator)
    
    # Optional fine-tuning phase
    print("Do you want to proceed with fine-tuning? (y/n)")
    proceed = input().lower().strip()
    
    fine_tune_history = None
    if proceed == 'y':
        print("Starting quick fine-tuning phase...")
        fine_tune_history = fine_tune_model(model, base_model, train_generator, validation_generator)
    
    # Evaluate
    results = evaluate_model(model, test_generator)
    
    # Plot history
    plot_training_history(history, fine_tune_history)
    
    print("CPU-optimized training and evaluation complete!")

if __name__ == "__main__":
    main()