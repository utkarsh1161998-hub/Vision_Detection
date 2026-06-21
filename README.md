import cv2
import numpy as np

def process_frame(frame):
    # 1. Convert to grayscale and blur to reduce factory image noise
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 2. Thresholding (Convert to Binary Black & White)
    # Adjust the threshold value (120) based on your conveyor belt's lighting
    _, thresh = cv2.threshold(blurred, 120, 255, cv2.THRESH_BINARY_INV)
    
    # 3. Morphological operations to close gaps inside the mechanical parts
    kernel = np.ones((3,3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    # 4. Find contours (the outlines of the parts)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    part_count = 0
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        
        # Filter out tiny specs (noise) or massive background shadows
        if 500 < area < 50000:
            part_count += 1
            
            # Calculate perimeter and shape circularity
            perimeter = cv2.arcLength(cnt, True)
            circularity = 4 * np.pi * (area / (perimeter ** 2)) if perimeter > 0 else 0
            
            # Draw the outline of the detected part
            cv2.drawContours(frame, [cnt], -1, (0, 255, 0), 2)
            
            # Get bounding box to label the part
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Classify part based on circularity (Example Logic)
            if circularity > 0.85:
                part_type = "Washer/Nut"
            elif circularity < 0.5:
                part_type = "Bolt/Long Part"
            else:
                part_type = "Component"
                
            # Draw bounding box and text label
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 1)
            cv2.putText(frame, f"{part_type} (Area: {int(area)})", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
    # Display total count on screen
    cv2.putText(frame, f"Total Parts on Belt: {part_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    return frame, thresh

# --- Main Execution Block ---
# Replace '0' with your industrial camera index or 'video.mp4' for a video file
cap = cv2.VideoCapture(0)

print("Starting Factory Vision System. Press 'q' to exit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from camera.")
        break
        
    output_frame, threshold_mask = process_frame(frame)
    
    # Show the actual detection and the binary mask side-by-side for calibration
    cv2.imshow("Factory Vision System - Live", output_frame)
    cv2.imshow("Threshold Mask (What the AI Sees)", threshold_mask)
    
    # Break loop on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
