import tensorflow as tf 
from tensorflow.keras import layers, models 
import matplotlib.pyplot as plt 
import numpy as np 
import os 
import zipfile 
url = "https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip" 
zip_path = tf.keras.utils.get_file('cats_and_dogs_filtered.zip', origin=url, extract=False) 
extract_path = '/tmp/cats_and_dogs_filtered' 
with zipfile.ZipFile(zip_path, 'r') as zip_ref: 
zip_ref.extractall(extract_path) 
train_dir = os.path.join(extract_path, 'cats_and_dogs_filtered', 'train') 
val_dir = os.path.join(extract_path, 'cats_and_dogs_filtered', 'validation') 
train_ds = tf.keras.utils.image_dataset_from_directory( 
train_dir, image_size=(64, 64), batch_size=16 
)  
val_ds = tf.keras.utils.image_dataset_from_directory( 
val_dir, image_size=(64, 64), batch_size=16 
) 
class_names = train_ds.class_names 
train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE) 
val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE) 
model = models.Sequential([ 
layers.Rescaling(1./255, input_shape=(64,64,3)), 
layers.Conv2D(16, (3,3), activation='relu'), 
layers.MaxPooling2D(), 
layers.Conv2D(32, (3,3), activation='relu'), 
layers.MaxPooling2D(), 
layers.Conv2D(64, (3,3), activation='relu'), 
layers.MaxPooling2D(), 
layers.Flatten(), 
layers.Dense(128, activation='relu'), 
layers.Dense(len(class_names), activation='softmax') 
]) 
model.compile( 
optimizer='adam', 
loss='sparse_categorical_crossentropy', 
metrics=['accuracy'] 
) 
history = model.fit(train_ds, validation_data=val_ds, epochs=5) 
loss, acc = model.evaluate(val_ds) 
print(f"\nValidation Accuracy: {acc*100:.2f}%") 
plt.figure(figsize=(12,5)) 
plt.subplot(1,2,1) 
plt.plot(history.history['accuracy'], label='Train Accuracy') 
plt.plot(history.history['val_accuracy'], label='Val Accuracy') 
plt.title('Accuracy over Epochs') 
plt.xlabel('Epoch') 
plt.ylabel('Accuracy') 
plt.legend() 
plt.subplot(1,2,2) 
plt.plot(history.history['loss'], label='Train Loss') 
plt.plot(history.history['val_loss'], label='Val Loss') 
plt.title('Loss over Epochs') 
plt.xlabel('Epoch') 
plt.ylabel('Loss') 
plt.legend() 
plt.show() 
num_batches_to_show = 2 
for batch_num, (images, labels) in enumerate(val_ds.take(num_batches_to_show)): 
preds = model.predict(images) 
predicted_classes = tf.argmax(preds, axis=1) 
plt.figure(figsize=(12,12)) 
for i in range(min(9, len(images))): 
plt.subplot(3,3,i+1) 
plt.imshow(images[i].numpy().astype("uint8")) 
actual = class_names[labels[i]] 
predicted = class_names[predicted_classes[i]] 
plt.title(f"Actual: {actual}\nPred: {predicted}") 
plt.axis("off") 
plt.suptitle(f"Batch {batch_num+1} Predictions", fontsize=16) 
plt.show() 
print(f"Batch {batch_num+1} Predictions:") 
for i in range(len(images)): 
print(f"Image {i+1}: Actual: {class_names[labels[i]]} | Predicted: 
{class_names[predicted_classes[i]]}") 
print("\n" + "="*50 + "\n") 
model.save("cats_vs_dogs_model.h5") 
print("Model saved as cats_vs_dogs_model.h5")