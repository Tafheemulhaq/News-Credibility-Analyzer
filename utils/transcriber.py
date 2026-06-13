import os
import whisper
from moviepy.editor import VideoFileClip

def transcribe_video(video_path, model_size="base"):
    """
    Extracts audio from a video file and transcribes it using OpenAI Whisper.

    Args:
        video_path (str): Path to the video file.
        model_size (str): Size of the Whisper model to use (e.g., 'tiny', 'base', 'small', 'medium', 'large').

    Returns:
        str: The transcribed text.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Temporary path for the extracted audio
    audio_path = "temp_audio.mp3"

    try:
        # Load the video clip and extract audio
        print(f"Extracting audio from {video_path}...")
        video = VideoFileClip(video_path)
        video.audio.write_audiofile(audio_path, logger=None)
        
        # Load the Whisper model
        print(f"Loading Whisper model ('{model_size}')...")
        model = whisper.load_model(model_size)

        # Transcribe the audio
        print("Transcribing audio...")
        result = model.transcribe(audio_path)
        
        return result["text"].strip()

    finally:
        # Clean up the temporary audio file
        if os.path.exists(audio_path):
            os.remove(audio_path)
        # Close the video clip to release resources
        if 'video' in locals():
            video.close()

if __name__ == "__main__":
    # Example usage (commented out by default)
    # text = transcribe_video("path/to/your/video.mp4")
    # print(text)
    pass
