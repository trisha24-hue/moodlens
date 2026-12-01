import os
import requests

def download_model():
    model_url = "https://huggingface.co/ravi86/mood_detector/resolve/main/my_model.h5"
    dest_dir = "models"
    dest_path = os.path.join(dest_dir, "emotion_model.h5")

    # Create models directory if it doesn't exist
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)
        print(f"Created directory: {dest_dir}")

    # Check if model is already downloaded
    if os.path.exists(dest_path):
        print(f"Model already exists at: {dest_path}")
        # Verify size (should be around 23 MB)
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"Model file size: {size_mb:.2f} MB")
        if size_mb > 5:  # basic check to ensure it's not a corrupted small text file
            return
        else:
            print("Model file seems corrupted or too small. Redownloading...")

    print(f"Downloading pre-trained FER2013 model from Hugging Face...")
    print(f"URL: {model_url}")
    print(f"Destination: {dest_path}")

    try:
        response = requests.get(model_url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024 * 1024  # 1 MB
        
        downloaded = 0
        with open(dest_path, 'wb') as f:
            for data in response.iter_content(block_size):
                f.write(data)
                downloaded += len(data)
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    print(f"Downloaded: {downloaded / (1024*1024):.2f}MB / {total_size / (1024*1024):.2f}MB ({percent:.1f}%)", end='\r')
                else:
                    print(f"Downloaded: {downloaded / (1024*1024):.2f}MB", end='\r')
        
        print(f"\nDownload complete! Model saved successfully to {dest_path}")
    except Exception as e:
        print(f"\nError downloading model: {e}")
        # Clean up partial download if any
        if os.path.exists(dest_path):
            try:
                os.remove(dest_path)
            except:
                pass
        raise

if __name__ == "__main__":
    download_model()
