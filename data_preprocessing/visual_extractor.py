import cv2
import os

def extract_frames(video_path, output_folder, frames_per_second=1):
    """
    Extracts frames from a video file at a specified rate and saves them as JPEGs.

    Args:
        video_path (str): Path to the input video file.
        output_folder (str): Folder to save the extracted JPEG frames.
        frames_per_second (int): Number of frames to extract per second.

    Returns:
        bool: True if extraction was successful, False otherwise.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return False

    fps = video.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        print("Error: Could not determine video FPS.")
        video.release()
        return False
        
    frame_interval = int(fps / frames_per_second)
    if frame_interval == 0:
        frame_interval = 1 

    frame_count = 0
    saved_count = 0

    print(f"Extracting frames from {video_path} at {frames_per_second} FPS...")

    while True:
        ret, frame = video.read()

        if not ret:
            break 

        if frame_count % frame_interval == 0:
            frame_filename = os.path.join(output_folder, f"frame_{saved_count:04d}.jpg")
            # Save at high quality (IMWRITE_JPEG_QUALITY range 0-100)
            cv2.imwrite(frame_filename, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            saved_count += 1

        frame_count += 1

    video.release()
    print(f"Extracted {saved_count} frames to {output_folder}")
    return True

if __name__ == "__main__":
    # Example usage
    # video_file = "path/to/your/video.mp4"
    # output_dir = "./temp_frames"
    # extract_frames(video_file, output_dir)
    pass
