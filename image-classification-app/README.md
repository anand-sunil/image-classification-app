# AI Image Classification Web Application

A modern web application that uses machine learning to classify images into different categories. The application features a beautiful UI, drag-and-drop functionality, and real-time image classification.

## Features

- 🖼️ Drag-and-drop image upload
- 🎯 Multiple image support
- 🤖 AI-powered image classification
- 📊 Real-time results display
- 📥 CSV export functionality
- 🎨 Modern, responsive UI
- 🔄 Interactive workflow

## Project Structure

```
image-classification-app/
├── app.py                 # Backend Flask application
├── templates/
│   └── index.html         # Frontend HTML template
├── static/
│   ├── uploads/          # Temporary storage for uploaded images
│   └── images/           # Categorized image storage
├── models/               # Machine learning models
└── workflow-diagram.svg  # Project workflow visualization
```

## Technology Stack

- **Frontend**: HTML5, CSS3, JavaScript
- **Backend**: Python, Flask
- **Machine Learning**: TensorFlow, OpenCV
- **Models**: ResNet50, InceptionV3, MobileNetV2

## Code Explanation

### Frontend (index.html)

The frontend consists of a modern, responsive web interface with the following components:

1. **Header Section**
   - Title and subtitle
   - Gradient background with overlay effects

2. **Upload Section**
   - Drag-and-drop zone
   - File input button
   - Image preview container
   - Upload and clear buttons

3. **Results Section**
   - Classification results display
   - Image cards with confidence scores
   - Export and try again buttons

4. **Styling**
   - Custom color scheme with CSS variables
   - Responsive design for all screen sizes
   - Modern animations and transitions
   - Custom scrollbar styling

5. **JavaScript Functionality**
   - Drag-and-drop handling
   - Image preview generation
   - File validation
   - API communication
   - Dynamic UI updates

### Backend (app.py)

The backend is a Flask application with the following components:

1. **Model Loading**
   - Custom trained model loading
   - Fallback to pre-trained models (ResNet50, InceptionV3, MobileNetV2)
   - Specialized detectors (face detection, etc.)

2. **Image Processing**
   - File validation
   - Image preprocessing
   - Multiple model ensemble predictions
   - Specialized detection algorithms

3. **Classification Categories**
   - Humans/People
   - Animals
   - Food
   - Places/Landscapes
   - Vehicles

4. **API Endpoints**
   - `/`: Main page
   - `/predict`: Image classification
   - `/export`: CSV export

5. **Specialized Detection**
   - Face detection using OpenCV
   - Color distribution analysis
   - Edge detection for vehicles
   - Landscape feature detection

## Workflow

The application follows this workflow (see workflow-diagram.svg):

1. System initialization
2. Model loading
3. Image upload
4. Image validation
5. Image processing
6. Classification
7. Results analysis
8. Results saving/export
9. UI update

## Setup and Installation

1. Clone the repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python app.py
   ```
4. Access the application at `http://localhost:5000`

## Dependencies

- Flask
- TensorFlow
- OpenCV
- NumPy
- Werkzeug

## Usage

1. Open the web application
2. Drag and drop images or click to browse
3. Click "Upload & Classify"
4. View classification results
5. Export results as CSV if needed

## Contributing

Feel free to submit issues and enhancement requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details. 