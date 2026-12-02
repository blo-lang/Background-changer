import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import mediapipe as mp
style_model = hub.load("https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2")
mp_selfie = mp.solutions.selfie_segmentation
segmenter = mp_selfie.SelfieSegmentation(model_selection=1)
style = cv2.imread("trees.png")
style = cv2.cvtColor(style, cv2.COLOR_BGR2RGB)
style = cv2.resize(style, (256, 256))
style = style.astype(np.float32) / 255.0
style = tf.convert_to_tensor(style[None, ...])
camera = cv2.VideoCapture(0)
while True:
    success, frame = camera.read()
    if not success:
        break
    frame = cv2.flip(frame, 1)
    original = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = cv2.resize(original, (256, 256))
    image = image.astype(np.float32) / 255.0 #convert to float so that tensorflow can read it
    image = tf.convert_to_tensor(image[None, ...])
    painted = style_model(image, style)[0][0].numpy()
    painted = np.clip(painted * 255, 0, 255).astype(np.uint8)
    results = segmenter.process(original)
    mask = results.segmentation_mask#Masking applies a background everywhere but the person in the frame/camera
    painted = cv2.resize(painted, (frame.shape[1], frame.shape[0]))
    mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
    mask = np.expand_dims(mask, axis=2)
    output = original * mask + painted * (1 - mask)
    output = np.clip(output, 0, 255).astype(np.uint8)
    output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
    cv2.imshow("Background Changer", output)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
camera.release()
cv2.destroyAllWindows()