# Hand Gesture Destroyer

An interactive Python application that uses hand gestures to "destroy" images in real-time using MediaPipe hand tracking and OpenCV visual effects.

## Features

- **Real-time Hand Tracking**: Uses MediaPipe to track both hands simultaneously
- **Pinch Gesture Detection**: Recognizes pinch gestures (thumb and index finger close together)
- **Destroy Strength Calculation**: Measures hand separation to calculate destruction power
- **Particle System**: Creates realistic particle effects when destroying images
- **Interactive UI**: Real-time strength bar and visual feedback

## Requirements

- Python 3.7+
- Webcam
- Good lighting for hand tracking

## Installation

1. Clone or download this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the application:
   ```bash
   python gesture_destroyer.py
   ```

2. **Instructions**:
   - Make pinch gestures with both hands (thumb and index finger close together)
   - Separate your hands to increase destroy strength
   - When strength reaches the threshold, the image will break apart into particles
   - Press 'q' to quit the application

## How It Works

1. **Hand Tracking**: MediaPipe detects and tracks hand landmarks in real-time
2. **Gesture Recognition**: Pinch gestures are detected by measuring distance between thumb tip and index finger tip
3. **Strength Calculation**: Destroy strength is calculated based on the separation distance between both hands
4. **Visual Effects**: When strength threshold is reached, the target image breaks into animated particles
5. **Particle System**: Particles have physics (velocity, gravity) and fade out over time

## Customization

You can customize various parameters in the code:

- `pinch_threshold`: Distance threshold for pinch detection
- `destroy_threshold`: Strength level required to trigger destruction
- `particle_lifetime`: How long particles last before disappearing
- `target_image`: Replace the default image with your own using `cv2.imread()`

## Troubleshooting

- **Poor hand tracking**: Ensure good lighting and keep hands clearly visible
- **Webcam not working**: Check if your webcam is properly connected and not in use by other applications
- **Performance issues**: Try reducing the frame resolution or particle count

## Dependencies

- `opencv-python`: Computer vision and image processing
- `mediapipe`: Hand tracking and gesture recognition
- `numpy`: Numerical computations and array operations

## License

This project is open source and available under the MIT License. 