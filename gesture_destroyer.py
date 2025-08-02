import cv2
import mediapipe as mp
import numpy as np
import math
from typing import Tuple, List, Optional
import time
import tkinter as tk
from tkinter import filedialog
import os

class HandGestureDestroyer:
    def __init__(self):
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        
        # Gesture tracking variables
        self.pinch_threshold = 0.08
        self.destroy_strength = 0.0
        self.is_destroying = False
        self.is_reassembling = False
        self.destroy_start_time = None
        
        # Image and particle variables
        self.target_image = None
        self.original_image = None
        self.image_pieces = []
        self.reassembly_pieces = []
        self.piece_size = 20
        self.disassembly_radius = 100
        
        # Load target image
        self.load_target_image()
        
    def load_target_image(self):
        """Load target image from file dialog"""
        # Hide the main window
        root = tk.Tk()
        root.withdraw()
        
        # Open file dialog
        file_path = filedialog.askopenfilename(
            title="Select an image to disassemble",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("All files", "*.*")
            ]
        )
        
        if file_path and os.path.exists(file_path):
            # Load the image
            self.original_image = cv2.imread(file_path)
            if self.original_image is not None:
                # Resize to reasonable size
                height, width = self.original_image.shape[:2]
                max_size = 400
                if height > max_size or width > max_size:
                    scale = max_size / max(height, width)
                    new_width = int(width * scale)
                    new_height = int(height * scale)
                    self.original_image = cv2.resize(self.original_image, (new_width, new_height))
                
                self.target_image = self.original_image.copy()
                print(f"Loaded image: {file_path}")
            else:
                print("Error loading image, using default")
                self.create_default_image()
        else:
            print("No image selected, using default")
            self.create_default_image()
        
        # Destroy the tkinter root
        root.destroy()
    
    def create_default_image(self):
        """Create a default image if none is selected"""
        self.original_image = np.ones((400, 600, 3), dtype=np.uint8) * 255
        
        # Draw a colorful rickshaw
        cv2.rectangle(self.original_image, (150, 200), (450, 320), (255, 100, 0), -1)
        cv2.rectangle(self.original_image, (120, 150), (480, 200), (0, 255, 255), -1)
        cv2.circle(self.original_image, (200, 350), 35, (0, 0, 0), -1)
        cv2.circle(self.original_image, (400, 350), 35, (0, 0, 0), -1)
        cv2.circle(self.original_image, (200, 350), 25, (100, 100, 100), -1)
        cv2.circle(self.original_image, (400, 350), 25, (100, 100, 100), -1)
        cv2.rectangle(self.original_image, (100, 180), (120, 220), (0, 0, 0), -1)
        cv2.rectangle(self.original_image, (180, 210), (420, 310), (200, 150, 0), -1)
        cv2.rectangle(self.original_image, (300, 160), (320, 190), (0, 0, 0), -1)
        
        self.target_image = self.original_image.copy()
    
    def calculate_distance(self, point1: Tuple[float, float], point2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance between two points"""
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def detect_pinch_gesture(self, hand_landmarks) -> bool:
        """Detect pinch gesture (thumb and index finger close together)"""
        if not hand_landmarks:
            return False
            
        thumb_tip = (
            hand_landmarks.landmark[self.mp_hands.HandLandmark.THUMB_TIP].x,
            hand_landmarks.landmark[self.mp_hands.HandLandmark.THUMB_TIP].y
        )
        index_tip = (
            hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP].x,
            hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP].y
        )
        
        distance = self.calculate_distance(thumb_tip, index_tip)
        return distance < self.pinch_threshold
    
    def get_finger_position(self, hand_landmarks) -> Optional[Tuple[int, int]]:
        """Get the position between thumb and index finger"""
        if not hand_landmarks:
            return None
            
        thumb_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.THUMB_TIP]
        index_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
        
        # Calculate midpoint between thumb and index finger
        mid_x = (thumb_tip.x + index_tip.x) / 2
        mid_y = (thumb_tip.y + index_tip.y) / 2
        
        return (mid_x, mid_y)
    
    def create_image_pieces(self, finger_pos: Tuple[float, float], frame_shape):
        """Create image pieces around the finger position"""
        if self.target_image is None:
            return []
        
        # Convert normalized coordinates to pixel coordinates
        frame_height, frame_width = frame_shape[:2]
        img_height, img_width = self.target_image.shape[:2]
        
        # Calculate image position in frame
        img_x = (frame_width - img_width) // 2
        img_y = (frame_height - img_height) // 2
        
        # Convert finger position to image coordinates
        finger_x = int((finger_pos[0] * frame_width - img_x) * img_width / (frame_width - 2 * img_x))
        finger_y = int((finger_pos[1] * frame_height - img_y) * img_height / (frame_height - 2 * img_y))
        
        # Clamp to image bounds
        finger_x = max(0, min(img_width - 1, finger_x))
        finger_y = max(0, min(img_height - 1, finger_y))
        
        # Create pieces around the finger position
        pieces = []
        radius = self.disassembly_radius
        
        for y in range(0, img_height, self.piece_size):
            for x in range(0, img_width, self.piece_size):
                distance = math.sqrt((x - finger_x)**2 + (y - finger_y)**2)
                
                if distance <= radius:
                    # Check if we can extract a full piece
                    if (x + self.piece_size <= img_width and 
                        y + self.piece_size <= img_height):
                        
                        # Extract piece from image
                        piece_img = self.target_image[y:y+self.piece_size, x:x+self.piece_size].copy()
                        
                        # Calculate direction from finger position
                        dir_x = x - finger_x
                        dir_y = y - finger_y
                        length = math.sqrt(dir_x**2 + dir_y**2)
                        
                        if length > 0:
                            # Normalize direction
                            dir_x /= length
                            dir_y /= length
                        else:
                            dir_x, dir_y = 0, 1
                        
                        # Create explosion effect - pieces fly away from finger position
                        explosion_speed = 300 + np.random.random() * 200
                        piece = {
                            'x': x + img_x,
                            'y': y + img_y,
                            'target_x': x + img_x,
                            'target_y': y + img_y,
                            'image': piece_img,
                            'vx': dir_x * explosion_speed + (np.random.random() - 0.5) * 100,
                            'vy': dir_y * explosion_speed + (np.random.random() - 0.5) * 100,
                            'rotation': np.random.random() * 360,  # Random rotation
                            'rotation_speed': (np.random.random() - 0.5) * 720,  # Rotation speed
                            'scale': 1.0 + np.random.random() * 0.5,  # Random scale
                            'assembled': False
                        }
                        pieces.append(piece)
                        
                        # Clear the piece from target image (create hole)
                        self.target_image[y:y+self.piece_size, x:x+self.piece_size] = (0, 0, 0)
        
        return pieces
    
    def update_pieces(self, dt: float, frame_shape=None):
        """Update piece positions and physics"""
        # Update disassembly pieces (no life timer - they stay until reassembly)
        for piece in self.image_pieces[:]:
            # Update position with physics
            piece['x'] += piece['vx'] * dt
            piece['y'] += piece['vy'] * dt
            
            # Add gravity and air resistance
            piece['vy'] += 150 * dt  # Gravity
            piece['vx'] *= 0.98  # Air resistance
            piece['vy'] *= 0.98  # Air resistance
            
            # Update rotation
            piece['rotation'] += piece['rotation_speed'] * dt
            
            # Update scale (pieces can shrink slightly)
            piece['scale'] *= 0.999
            
            # Only remove if they go too far off screen
            if (piece['x'] < -100 or piece['x'] > frame_shape[1] + 100 or 
                piece['y'] < -100 or piece['y'] > frame_shape[0] + 100):
                self.image_pieces.remove(piece)
        
        # Update reassembly pieces
        for piece in self.reassembly_pieces[:]:
            # Move towards target position
            dx = piece['target_x'] - piece['x']
            dy = piece['target_y'] - piece['y']
            
            piece['x'] += dx * 8 * dt  # Faster reassembly
            piece['y'] += dy * 8 * dt
            
            # Reset rotation and scale during reassembly
            piece['rotation'] *= 0.9
            piece['scale'] = 1.0 + (piece['scale'] - 1.0) * 0.9
            
            # Check if assembled
            if abs(dx) < 5 and abs(dy) < 5:
                piece['assembled'] = True
                # Restore piece to target image
                img_height, img_width = self.target_image.shape[:2]
                
                if frame_shape:
                    frame_height, frame_width = frame_shape[:2]
                    # Calculate image coordinates from target coordinates
                    img_y = piece['target_y'] - (frame_height - img_height) // 2
                    img_x = piece['target_x'] - (frame_width - img_width) // 2
                else:
                    # Fallback to assuming 640x480 frame
                    img_y = piece['target_y'] - (480 - img_height) // 2
                    img_x = piece['target_x'] - (640 - img_width) // 2
                
                if 0 <= img_y < img_height and 0 <= img_x < img_width:
                    self.target_image[img_y:img_y+self.piece_size, img_x:img_x+self.piece_size] = piece['image']
                self.reassembly_pieces.remove(piece)
        
        # Check if reassembly is complete
        if self.is_reassembling and len(self.reassembly_pieces) == 0:
            self.is_reassembling = False
            # Ensure the image is completely restored
            if self.original_image is not None:
                self.target_image = self.original_image.copy()
    
    def draw_pieces(self, frame):
        """Draw image pieces on the frame"""
        # Draw disassembly pieces
        for piece in self.image_pieces:
            # Get piece position
            x = int(piece['x'])
            y = int(piece['y'])
            
            # Check bounds
            if (x >= 0 and y >= 0 and 
                x + self.piece_size <= frame.shape[1] and 
                y + self.piece_size <= frame.shape[0]):
                
                # Apply rotation and scaling
                piece_img = piece['image'].copy()
                
                # Scale the piece
                if piece['scale'] != 1.0:
                    new_size = int(self.piece_size * piece['scale'])
                    if new_size > 0:
                        piece_img = cv2.resize(piece_img, (new_size, new_size))
                
                # Apply rotation
                if piece['rotation'] != 0:
                    height, width = piece_img.shape[:2]
                    center = (width // 2, height // 2)
                    rotation_matrix = cv2.getRotationMatrix2D(center, piece['rotation'], 1.0)
                    piece_img = cv2.warpAffine(piece_img, rotation_matrix, (width, height))
                
                # Calculate final position and size
                final_size = piece_img.shape[0]
                x_offset = (final_size - self.piece_size) // 2
                y_offset = (final_size - self.piece_size) // 2
                
                # Draw the transformed piece
                if (x - x_offset >= 0 and y - y_offset >= 0 and 
                    x - x_offset + final_size <= frame.shape[1] and 
                    y - y_offset + final_size <= frame.shape[0]):
                    
                    frame[y-y_offset:y-y_offset+final_size, x-x_offset:x-x_offset+final_size] = piece_img
        
        # Draw reassembly pieces
        for piece in self.reassembly_pieces:
            if not piece['assembled']:
                x = int(piece['x'])
                y = int(piece['y'])
                
                # Check bounds
                if (x >= 0 and y >= 0 and 
                    x + self.piece_size <= frame.shape[1] and 
                    y + self.piece_size <= frame.shape[0]):
                    
                    # Draw piece with green border to show it's reassembling
                    cv2.rectangle(frame, 
                                (x, y), 
                                (x + self.piece_size, y + self.piece_size), 
                                (0, 255, 0), 2)
                    
                    # Also draw the piece image
                    if piece['image'].shape[:2] == (self.piece_size, self.piece_size):
                        frame[y:y+self.piece_size, x:x+self.piece_size] = piece['image']
    
    def draw_ui(self, frame, strength: float):
        """Draw UI elements on the frame"""
        height, width = frame.shape[:2]
        
        # Draw title
        cv2.putText(frame, "Disassemble and Reassemble with Finger Gestures", 
                   (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Draw status
        if self.is_destroying:
            status = "Disassembling..."
        elif self.is_reassembling:
            status = "Reassembling..."
        else:
            status = "Ready"
        
        cv2.putText(frame, f"Status: {status}", 
                   (20, height - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Instructions
        cv2.putText(frame, "Pinch to disassemble, Release to reassemble", 
                   (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def process_frame(self, frame):
        """Process a single frame"""
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe
            results = self.hands.process(rgb_frame)
            
            # Track hands and gestures
            left_finger_pos = None
            right_finger_pos = None
            
            if results.multi_hand_landmarks:
                for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    # Draw hand landmarks
                    self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    
                    # Check for pinch gesture
                    if self.detect_pinch_gesture(hand_landmarks):
                        # Get finger position
                        finger_pos = self.get_finger_position(hand_landmarks)
                        
                        # Determine hand (left or right)
                        if results.multi_handedness:
                            handedness = results.multi_handedness[i].classification[0].label
                            if handedness == "Left":
                                left_finger_pos = finger_pos
                            else:
                                right_finger_pos = finger_pos
                        
                        # Draw pinch indicator
                        thumb_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.THUMB_TIP]
                        index_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
                        
                        thumb_pos = (int(thumb_tip.x * frame.shape[1]), int(thumb_tip.y * frame.shape[0]))
                        index_pos = (int(index_tip.x * frame.shape[1]), int(index_tip.y * frame.shape[0]))
                        
                        # Use different colors for left and right hands
                        if handedness == "Left":
                            color = (0, 0, 255)  # Red for left hand
                        else:
                            color = (255, 0, 0)  # Blue for right hand
                        
                        cv2.circle(frame, thumb_pos, 8, color, -1)
                        cv2.circle(frame, index_pos, 8, color, -1)
                        cv2.line(frame, thumb_pos, index_pos, color, 2)
            
            # Handle disassembly and reassembly
            if left_finger_pos or right_finger_pos:
                if not self.is_destroying:
                    self.is_destroying = True
                    self.is_reassembling = False
                    
                    # Create pieces at finger positions
                    if left_finger_pos:
                        pieces = self.create_image_pieces(left_finger_pos, frame.shape)
                        if pieces:
                            self.image_pieces.extend(pieces)
                    
                    if right_finger_pos:
                        pieces = self.create_image_pieces(right_finger_pos, frame.shape)
                        if pieces:
                            self.image_pieces.extend(pieces)
            else:
                # No pinch gestures - start reassembly
                if self.is_destroying and not self.is_reassembling:
                    self.is_destroying = False
                    self.is_reassembling = True
                    
                    # Move pieces to reassembly queue
                    self.reassembly_pieces.extend(self.image_pieces)
                    self.image_pieces.clear()
                    
                    # If no pieces to reassemble, restore the original image
                    if len(self.reassembly_pieces) == 0 and self.original_image is not None:
                        self.target_image = self.original_image.copy()
            
            # Update pieces
            dt = 1.0 / 30.0
            self.update_pieces(dt, frame.shape)
            
            # Draw target image when not destroying
            if not self.is_destroying and len(self.image_pieces) == 0 and len(self.reassembly_pieces) == 0:
                if self.target_image is not None:
                    height, width = frame.shape[:2]
                    img_height, img_width = self.target_image.shape[:2]
                    
                    x_offset = (width - img_width) // 2
                    y_offset = (height - img_height) // 2
                    
                    roi = frame[y_offset:y_offset + img_height, x_offset:x_offset + img_width]
                    alpha = 0.8
                    blended = cv2.addWeighted(roi, 1 - alpha, self.target_image, alpha, 0)
                    frame[y_offset:y_offset + img_height, x_offset:x_offset + img_width] = blended
            
            # Draw pieces
            self.draw_pieces(frame)
            
            # Draw UI
            self.draw_ui(frame, 0.0)
            
            return frame
            
        except Exception as e:
            print(f"Error in process_frame: {e}")
            return frame
    
    def run(self):
        """Main application loop"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("Hand Gesture Disassembler Started!")
        print("Instructions:")
        print("- Make pinch gestures with your hands")
        print("- The image will disassemble around your finger positions")
        print("- Release the pinch to reassemble the image")
        print("- Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Process frame
            frame = self.process_frame(frame)
            
            # Display frame
            cv2.imshow("Hand Gesture Disassembler", frame)
            
            # Exit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    # Create and run the application
    app = HandGestureDestroyer()
    app.run()


