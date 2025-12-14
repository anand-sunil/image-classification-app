# app.py
import os
import numpy as np
from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
import shutil
import time

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['CATEGORIES_FOLDER'] = 'static/images'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Categories the model was trained on (must match training order)
CATEGORIES = ['Humans_People', 'Animals', 'Food', 'Places_Landscapes', 'Vehicles']

# Ensure category directories exist
for category in CATEGORIES:
    category_dir = os.path.join(app.config['CATEGORIES_FOLDER'], category)
    os.makedirs(category_dir, exist_ok=True)

# Global variable to track which model is being used
using_custom_model = True

# Load the trained model
try:
    model = tf.keras.models.load_model('models/image_classifier_model')
    print("Custom trained model loaded successfully!")
except Exception as e:
    print(f"Error loading custom model: {e}")
    print("Initializing specialized detectors for accurate classification...")
    
    # Try to import and load specialized detection models
    try:
        import cv2
        # Face detector for human detection
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Try to also load a more accurate face detector for better performance
        try:
            # DNN-based face detector performs much better than Haar cascade
            face_proto = "models/deploy.prototxt"
            face_model = "models/res10_300x300_ssd_iter_140000.caffemodel"
            face_net = cv2.dnn.readNetFromCaffe(face_proto, face_model)
            has_dnn_face_detection = True
            print("OpenCV DNN face detection loaded successfully!")
        except Exception as e:
            print(f"Could not load DNN face detection: {e}")
            has_dnn_face_detection = False
            
        has_face_detection = True
        print("OpenCV face detection loaded successfully!")
    except Exception as e:
        print(f"Could not load face detection: {e}")
        has_face_detection = False
    
    print("Falling back to pre-trained models for classification...")
    using_custom_model = False
    
    # Load specialized image classifier for improved accuracy
    from tensorflow.keras.applications import ResNet50, InceptionV3, MobileNetV2
    
    # Use multiple models for ensemble prediction
    try:
        imagenet_model = ResNet50(weights='imagenet')
        print("ResNet50 ImageNet classifier loaded successfully!")
        
        # Try to load additional models for better accuracy
        try:
            inception_model = InceptionV3(weights='imagenet')
            print("InceptionV3 model loaded successfully!")
            has_inception = True
        except Exception as e:
            print(f"Could not load InceptionV3: {e}")
            has_inception = False
            
        try:
            mobilenet_model = MobileNetV2(weights='imagenet')
            print("MobileNetV2 model loaded successfully!")
            has_mobilenet = True
        except Exception as e:
            print(f"Could not load MobileNetV2: {e}")
            has_mobilenet = False
    except Exception as e:
        print(f"Error loading models: {e}")
        # If ResNet fails, ensure we have at least one model
        try:
            imagenet_model = MobileNetV2(weights='imagenet')
            has_mobilenet = True
            has_inception = False
            print("Falling back to MobileNetV2")
        except:
            print("ERROR: Could not load any classification model!")

def format_category_name(category):
    """Format category name for display"""
    return category.replace('_', '/')

def detect_faces_dnn(file_path):
    """Detect faces using more accurate DNN model with improved parameters to reduce false positives"""
    try:
        if not has_dnn_face_detection:
            return False, 0
            
        # Load image
        img = cv2.imread(file_path)
        if img is None:
            return False, 0
            
        # Get image dimensions
        (h, w) = img.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(
            cv2.resize(img, (300, 300)), 1.0, (300, 300), 
            (104.0, 177.0, 123.0), swapRB=False, crop=False
        )
        
        # Pass blob through the network
        face_net.setInput(blob)
        detections = face_net.forward()
        
        # Count faces with confidence > 0.7 (increased threshold from 0.5)
        face_count = 0
        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.7:  # Increased confidence threshold
                face_count += 1
                
        return face_count > 0, face_count
    except Exception as e:
        print(f"Error in DNN face detection: {e}")
        return False, 0

def detect_faces(file_path):
    """Detect faces in the image using OpenCV with improved parameters"""
    # First try DNN-based detector if available (more accurate)
    if has_dnn_face_detection:
        has_faces, num_faces = detect_faces_dnn(file_path)
        if has_faces:
            return has_faces, num_faces
    
    try:
        if not has_face_detection:
            return False, 0
            
        # Load image
        img = cv2.imread(file_path)
        if img is None:
            return False, 0
            
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Perform histogram equalization to improve detection
        gray = cv2.equalizeHist(gray)
        
        # Detect faces with stricter parameters
        faces1 = face_cascade.detectMultiScale(gray, 1.2, 7, minSize=(40, 40))  # Increased minSize and minNeighbors
        faces2 = face_cascade.detectMultiScale(gray, 1.3, 6, minSize=(50, 50))
        
        # Combine detections
        faces = np.vstack([faces1, faces2]) if len(faces1) > 0 and len(faces2) > 0 else \
                faces1 if len(faces1) > 0 else faces2 if len(faces2) > 0 else np.array([])
        
        # Validate face detections - check for typical face aspect ratio
        validated_faces = []
        for (x, y, w, h) in faces:
            aspect_ratio = float(w) / h
            # Typical face aspect ratio is between 0.8 and 1.2
            if 0.8 <= aspect_ratio <= 1.2:
                validated_faces.append((x, y, w, h))
        
        # Return True if validated faces are detected, along with count
        return len(validated_faces) > 0, len(validated_faces)
    except Exception as e:
        print(f"Error in Haar cascade face detection: {e}")
        return False, 0

def analyze_color_distribution(img_array):
    """Analyze color distribution to identify food, landscapes, etc."""
    try:
        # Convert to HSV color space
        import cv2
        img = np.uint8(img_array * 255)  # Convert back to 0-255 range
        hsv_img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        
        # Calculate color histograms
        h_hist = cv2.calcHist([hsv_img], [0], None, [180], [0, 180])
        s_hist = cv2.calcHist([hsv_img], [1], None, [256], [0, 256])
        v_hist = cv2.calcHist([hsv_img], [2], None, [256], [0, 256])
        
        # Normalize histograms
        h_hist = cv2.normalize(h_hist, h_hist).flatten()
        s_hist = cv2.normalize(s_hist, s_hist).flatten()
        v_hist = cv2.normalize(v_hist, v_hist).flatten()
        
        # Color features
        avg_hsv = np.mean(hsv_img, axis=(0, 1))
        std_hsv = np.std(hsv_img, axis=(0, 1))
        
        # Calculate dominant colors
        h_dominant = np.argmax(h_hist)
        s_dominant = np.argmax(s_hist)
        v_dominant = np.argmax(v_hist)
        
        return {
            'avg_hsv': avg_hsv,
            'std_hsv': std_hsv,
            'h_dominant': h_dominant,
            's_dominant': s_dominant,
            'v_dominant': v_dominant,
            'h_hist': h_hist,
            's_hist': s_hist,
            'v_hist': v_hist
        }
    except Exception as e:
        print(f"Error analyzing color distribution: {e}")
        return None

def detect_food(img_array, decoded_predictions):
    """Enhanced food detection using multiple signals"""
    food_score = 0
    
    # Expanded list of ImageNet classes commonly associated with food
    food_classes = [
        # Common foods
        'pizza', 'hamburger', 'hot_dog', 'sandwich', 'ice_cream', 
        'guacamole', 'spaghetti', 'trifle', 'plate', 'bowl', 'cup',
        'menu', 'fork', 'soup', 'bread', 'cake', 'chocolate', 'pretzel',
        'burrito', 'custard', 'pie', 'coffee', 'wine', 'beer',
        # Additional food items
        'pasta', 'noodle', 'rice', 'steak', 'roast', 'grill', 'bake',
        'fruit', 'apple', 'banana', 'orange', 'strawberry', 'grape', 'melon',
        'vegetable', 'salad', 'tomato', 'potato', 'carrot', 'broccoli',
        'breakfast', 'lunch', 'dinner', 'dessert', 'snack', 'meal',
        'restaurant', 'cafe', 'dining', 'kitchen', 'cook', 'chef',
        'cocktail', 'juice', 'drink', 'beverage', 'bottle', 'glass',
        'candy', 'sweet', 'cookie', 'cupcake', 'muffin', 'donut',
        'meat', 'beef', 'pork', 'chicken', 'fish', 'seafood',
        'egg', 'cheese', 'yogurt', 'milk', 'cream', 'butter'
    ]
    
    # Check if any food-related class is in the top predictions
    for _, label, score in decoded_predictions:
        label = label.lower()
        # Direct match
        if any(food_class == label for food_class in food_classes):
            food_score += float(score) * 2.0  # Strong boost for exact matches
        # Partial match
        elif any(food_class in label for food_class in food_classes):
            food_score += float(score) * 1.5  # Boost food scores
    
    # Check color distribution for food-like patterns
    color_data = analyze_color_distribution(img_array)
    if color_data:
        avg_hsv = color_data['avg_hsv']
        std_hsv = color_data['std_hsv']
        
        # Food often has high saturation and medium-high value
        if avg_hsv[1] > 60 and avg_hsv[2] > 120:
            food_score += 0.3
            
        # Food often has color variety (high std deviation)
        if std_hsv[0] > 30 and std_hsv[1] > 40:
            food_score += 0.2
            
        # Many foods have yellow/orange/red hues (0-30 in OpenCV HSV)
        h_hist = color_data['h_hist']
        food_hue_range = np.sum(h_hist[0:30])
        if food_hue_range > 0.3:
            food_score += 0.2
    
    print(f"Food detection score: {food_score:.4f}")
    return food_score > 0.5  # Adjusted threshold for food detection

def detect_animal(decoded_predictions):
    """Enhanced animal detection with more comprehensive keywords"""
    animal_score = 0
    
    # Expanded list of animal classes in ImageNet
    animal_classes = [
        # Mammals
        'cat', 'dog', 'bird', 'fish', 'snake', 'spider', 'insect',
        'rabbit', 'hamster', 'mouse', 'horse', 'cow', 'sheep', 'elephant',
        'bear', 'zebra', 'giraffe', 'monkey', 'fox', 'wolf', 'tiger', 'lion',
        'frog', 'turtle', 'penguin', 'butterfly', 'bee', 'beetle', 'squirrel',
        'rodent', 'mammal', 'domestic', 'pet', 'animal',
        # Additional animals
        'deer', 'moose', 'elk', 'bison', 'buffalo', 'camel', 'goat', 'pig',
        'seal', 'walrus', 'otter', 'raccoon', 'skunk', 'badger', 'weasel',
        'leopard', 'cheetah', 'panther', 'jaguar', 'lynx', 'hyena', 'coyote',
        'whale', 'dolphin', 'shark', 'octopus', 'squid', 'crab', 'lobster',
        'eagle', 'hawk', 'falcon', 'owl', 'vulture', 'sparrow', 'finch', 
        'canary', 'parrot', 'woodpecker', 'duck', 'goose', 'swan', 'chicken',
        'turkey', 'peacock', 'pheasant', 'heron', 'stork', 'flamingo',
        'lizard', 'gecko', 'iguana', 'chameleon', 'crocodile', 'alligator',
        'toad', 'salamander', 'newt', 'tortoise', 'dinosaur',
        'ant', 'wasp', 'hornet', 'dragonfly', 'mosquito', 'fly', 'cockroach',
        'cricket', 'grasshopper', 'locust', 'ladybug', 'aphid', 'worm',
        'snail', 'slug', 'jellyfish', 'starfish', 'coral', 'anemone',
        'paw', 'fur', 'feather', 'scale', 'wing', 'beak', 'tail'
    ]
    
    exact_animal_matches = 0
    
    # Check if any animal-related class is in the top predictions
    for i, (_, label, score) in enumerate(decoded_predictions):
        label = label.lower()
        
        # Position weight decreases based on position in results
        position_weight = 1.0 - (i * 0.1)  # 1.0, 0.9, 0.8, ...
        weighted_score = float(score) * position_weight
        
        # Direct match (higher confidence)
        if any(animal_class == label for animal_class in animal_classes):
            animal_score += weighted_score * 2.0  # Strong boost for exact matches
            exact_animal_matches += 1
        # Partial match
        elif any(animal_class in label for animal_class in animal_classes):
            animal_score += weighted_score * 1.5  # Boost animal scores
    
    # Additional boost if multiple direct animal matches
    if exact_animal_matches >= 2:
        animal_score += 0.5
    
    print(f"Animal detection score: {animal_score:.4f}")
    return animal_score > 0.35  # Adjusted threshold for animal detection

def detect_vehicle(decoded_predictions, img_array):
    """Detect vehicles using multi-signal approach"""
    vehicle_score = 0
    
    # Comprehensive list of vehicle types
    vehicle_classes = [
        # Road vehicles
        'car', 'truck', 'bus', 'van', 'suv', 'minivan',
        'motorcycle', 'bicycle', 'scooter', 'taxi', 'ambulance',
        'fire_truck', 'police_car', 'race_car', 'jeep', 'tractor',
        'trailer', 'wagon', 'cart', 'rv', 'camper', 'limousine',
        # Rail vehicles
        'train', 'locomotive', 'subway', 'tram', 'trolley', 'monorail',
        # Water vehicles
        'boat', 'ship', 'sailboat', 'yacht', 'canoe', 'kayak',
        'cruise_ship', 'ferry', 'battleship', 'submarine', 'speedboat',
        # Air vehicles
        'airplane', 'jet', 'helicopter', 'glider', 'blimp',
        'rocket', 'space_shuttle', 'satellite', 'drone',
        # Vehicle parts and synonyms
        'vehicle', 'transport', 'wheel', 'tire', 'steering', 'windshield',
        'bumper', 'hood', 'trunk', 'engine', 'motor', 'transmission',
        'taillight', 'headlight', 'dashboard', 'seat', 'airbag',
        'gearshift', 'pedal', 'brake', 'accelerator', 'chassis',
        'convertible', 'coupe', 'sedan', 'hatchback', 'pickup'
    ]
    
    # Check predictions against keywords
    exact_vehicle_matches = 0
    for i, (_, label, score) in enumerate(decoded_predictions):
        label = label.lower()
        
        # Position weight
        position_weight = 1.0 - (i * 0.05)  # 1.0, 0.95, 0.9, ...
        weighted_score = float(score) * position_weight
        
        # Direct match
        if any(vehicle_class == label for vehicle_class in vehicle_classes):
            vehicle_score += weighted_score * 2.0
            exact_vehicle_matches += 1
        # Partial match
        elif any(vehicle_class in label for vehicle_class in vehicle_classes):
            vehicle_score += weighted_score * 1.5
    
    # Boost score if multiple direct vehicle matches
    if exact_vehicle_matches >= 2:
        vehicle_score += 0.4
        
    # Try to use edge detection to identify vehicle shapes
    try:
        import cv2
        img = np.uint8(img_array * 255)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Apply Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Count edges - vehicles often have many straight edges
        edge_ratio = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        # If moderate to high edge content, boost vehicle score
        if 0.05 < edge_ratio < 0.25:
            vehicle_score += 0.3
    except Exception as e:
        print(f"Error in vehicle edge detection: {e}")
    
    print(f"Vehicle detection score: {vehicle_score:.4f}")
    return vehicle_score > 0.4, vehicle_score

def detect_landscape(img_array, decoded_predictions):
    """Improved landscape detection"""
    landscape_score = 0
    
    # Comprehensive landscape keywords
    landscape_classes = [
        # Natural landscapes
        'mountain', 'hill', 'valley', 'cliff', 'canyon', 'plateau',
        'forest', 'woods', 'jungle', 'rainforest', 'grove', 'orchard',
        'meadow', 'grassland', 'prairie', 'savanna', 'steppe', 'tundra',
        'desert', 'dune', 'oasis', 'wasteland', 'badlands',
        'beach', 'coast', 'shore', 'bay', 'cove', 'peninsula', 'isthmus',
        'island', 'archipelago', 'atoll', 'reef',
        'ocean', 'sea', 'lake', 'pond', 'pool', 'lagoon', 'river', 'stream',
        'creek', 'brook', 'waterfall', 'cascade', 'delta', 'estuary',
        'glacier', 'iceberg', 'ice sheet', 'snowfield', 'avalanche',
        'volcano', 'crater', 'geyser', 'hot spring', 'cave', 'cavern',
        # Urban/man-made landscapes
        'city', 'town', 'village', 'suburb', 'neighborhood', 'downtown',
        'skyline', 'street', 'road', 'highway', 'freeway', 'path', 'trail',
        'bridge', 'tunnel', 'dam', 'levee', 'canal', 'aqueduct',
        'building', 'skyscraper', 'tower', 'cathedral', 'castle', 'palace',
        'house', 'cottage', 'cabin', 'farm', 'barn', 'silo', 'windmill',
        'monument', 'statue', 'memorial', 'ruins', 'archaeological site',
        'park', 'garden', 'courtyard', 'plaza', 'square', 'campus',
        'cemetery', 'graveyard', 'battlefield', 'stadium', 'arena',
        # Sky features
        'sky', 'cloud', 'sunrise', 'sunset', 'dawn', 'dusk', 'horizon',
        'rainbow', 'lightning', 'thunder', 'storm', 'rain', 'snow', 'fog',
        'mist', 'haze', 'smog', 'aurora', 'star', 'moon', 'sun',
        # Seasons and weather
        'spring', 'summer', 'autumn', 'fall', 'winter', 
        'sunny', 'cloudy', 'rainy', 'snowy', 'foggy', 'stormy',
        # Generic terms
        'landscape', 'scenery', 'vista', 'panorama', 'outlook',
        'nature', 'outdoors', 'environment', 'ecosystem', 'biome',
        'wilderness', 'rural', 'urban', 'suburban', 'countryside'
    ]
    
    # Check for landscape concepts in predictions
    for i, (_, label, score) in enumerate(decoded_predictions):
        label = label.lower()
        
        # Position weight
        position_weight = 1.0 - (i * 0.05)
        weighted_score = float(score) * position_weight
        
        # Direct match
        if any(landscape_class == label for landscape_class in landscape_classes):
            landscape_score += weighted_score * 1.8
        # Partial match
        elif any(landscape_class in label for landscape_class in landscape_classes):
            landscape_score += weighted_score * 1.4
    
    # Analyze image composition for landscape characteristics
    color_data = analyze_color_distribution(img_array)
    if color_data:
        avg_hsv = color_data['avg_hsv']
        
        # Check for blue sky (typically in upper part of image)
        try:
            img = np.uint8(img_array * 255)
            h, w, _ = img.shape
            top_third = img[:h//3, :, :]
            
            # Convert to HSV for better color analysis
            top_hsv = cv2.cvtColor(top_third, cv2.COLOR_RGB2HSV)
            
            # Blue sky has hue around 100-140 in OpenCV HSV
            blue_mask = cv2.inRange(top_hsv, (90, 40, 80), (150, 255, 255))
            blue_pixels = np.sum(blue_mask > 0)
            blue_ratio = blue_pixels / (top_third.shape[0] * top_third.shape[1])
            
            # If significant blue content in top third, likely sky
            if blue_ratio > 0.25:
                landscape_score += 0.5
                print(f"Detected likely sky in top third: {blue_ratio:.2f}")
        except Exception as e:
            print(f"Error analyzing sky: {e}")
        
        # Look for horizon line using edge detection
        try:
            img = np.uint8(img_array * 255)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            
            # Apply Canny edge detection
            edges = cv2.Canny(gray, 50, 150)
            
            # Look for horizontal lines in the middle third of the image
            middle_third = edges[h//3:2*h//3, :]
            
            # Apply Hough transform to detect lines
            lines = cv2.HoughLinesP(middle_third, 1, np.pi/180, 
                                   threshold=80, minLineLength=w//4, maxLineGap=20)
            
            if lines is not None and len(lines) > 0:
                horizontal_lines = 0
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
                    # Almost horizontal lines
                    if angle < 10 or angle > 170:
                        horizontal_lines += 1
                
                if horizontal_lines > 0:
                    landscape_score += 0.3
                    print(f"Detected {horizontal_lines} potential horizon lines")
        except Exception as e:
            print(f"Error detecting horizon: {e}")
        
        # Check for natural green vegetation (common in landscapes)
        try:
            # Green vegetation has hue around 35-85 in OpenCV HSV
            img = np.uint8(img_array * 255)
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            green_mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
            green_pixels = np.sum(green_mask > 0)
            green_ratio = green_pixels / (hsv.shape[0] * hsv.shape[1])
            
            # If significant green content, likely vegetation
            if green_ratio > 0.15:
                landscape_score += 0.4
                print(f"Detected likely vegetation: {green_ratio:.2f}")
        except Exception as e:
            print(f"Error analyzing vegetation: {e}")
    
    print(f"Landscape detection score: {landscape_score:.4f}")
    return landscape_score > 0.5, landscape_score

def preprocess_image(file_path):
    """Preprocess image for prediction"""
    img = image.load_img(file_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    
    if using_custom_model:
        # Standard normalization for custom model
        img_array = img_array / 255.0
    else:
        # Use ResNet50 specific preprocessing for ResNet
        img_array_resnet = resnet_preprocess(image.img_to_array(img))
        img_array_resnet = np.expand_dims(img_array_resnet, axis=0)
        
        # Regular normalization for other processing
        img_array = img_array / 255.0
        
        return img_array, img_array_resnet
        
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def ensemble_predictions(file_path, img_array_resnet):
    """Get predictions from multiple models for better accuracy"""
    from tensorflow.keras.applications.resnet50 import decode_predictions as resnet_decode
    from tensorflow.keras.applications.inception_v3 import decode_predictions as inception_decode
    from tensorflow.keras.applications.inception_v3 import preprocess_input as inception_preprocess
    from tensorflow.keras.applications.mobilenet_v2 import decode_predictions as mobilenet_decode
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
    
    results = []
    
    # Get ResNet predictions
    preds_resnet = imagenet_model.predict(img_array_resnet)
    decoded_resnet = resnet_decode(preds_resnet, top=15)[0]
    results.append(decoded_resnet)
    
    # Get InceptionV3 predictions if available
    if has_inception:
        try:
            img = image.load_img(file_path, target_size=(299, 299))  # InceptionV3 uses 299x299
            img_array = image.img_to_array(img)
            img_array_inception = inception_preprocess(img_array)
            img_array_inception = np.expand_dims(img_array_inception, axis=0)
            
            preds_inception = inception_model.predict(img_array_inception)
            decoded_inception = inception_decode(preds_inception, top=15)[0]
            results.append(decoded_inception)
        except Exception as e:
            print(f"Error getting InceptionV3 predictions: {e}")
    
    # Get MobileNetV2 predictions if available
    if has_mobilenet:
        try:
            img = image.load_img(file_path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array_mobilenet = mobilenet_preprocess(img_array)
            img_array_mobilenet = np.expand_dims(img_array_mobilenet, axis=0)
            
            preds_mobilenet = mobilenet_model.predict(img_array_mobilenet)
            decoded_mobilenet = mobilenet_decode(preds_mobilenet, top=15)[0]
            results.append(decoded_mobilenet)
        except Exception as e:
            print(f"Error getting MobileNetV2 predictions: {e}")
    
    # Consolidate results using weighted averaging
    combined_results = {}
    model_weights = [1.0]  # ResNet weight
    
    if has_inception:
        model_weights.append(0.8)  # InceptionV3 weight
        
    if has_mobilenet:
        model_weights.append(0.7)  # MobileNetV2 weight
    
    # Normalize weights
    model_weights = [w / sum(model_weights) for w in model_weights]
    
    # Combine all predictions with their weights
    for i, decoded in enumerate(results):
        weight = model_weights[i]
        for _, label, score in decoded:
            label = label.lower()
            if label in combined_results:
                combined_results[label] += float(score) * weight
            else:
                combined_results[label] = float(score) * weight
    
    # Convert back to the format (_, label, score)
    final_results = []
    for label, score in sorted(combined_results.items(), key=lambda x: x[1], reverse=True):
        final_results.append((None, label, score))
    
    # Return top 15
    return final_results[:15]

def predict_image_with_fallback(file_path):
    """Make improved predictions using specialized detection with balanced scoring"""
    from tensorflow.keras.applications.resnet50 import decode_predictions
    
    # Load and preprocess the image
    img = image.load_img(file_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    normalized_img = img_array / 255.0  # For general analysis
    
    if using_custom_model:
        # Use standard preprocessing for custom model
        img_array_input = np.expand_dims(normalized_img, axis=0)
        
        # Get prediction from custom model
        predictions = model.predict(img_array_input)
        pred_class = np.argmax(predictions[0])
        confidence = float(predictions[0][pred_class])
        
        # Get category
        category = CATEGORIES[pred_class]
        return category, confidence * 100
    else:
        # If using fallback models, use ensemble predictions
        resnet_img = resnet_preprocess(img_array)
        resnet_img = np.expand_dims(resnet_img, axis=0)
        
        # Get ensemble predictions
        decoded = ensemble_predictions(file_path, resnet_img)
        
        print("Ensemble ImageNet predictions:")
        for _, label, score in decoded[:5]:  # Print top 5 predictions
            print(f"  {label}: {score:.4f}")
        
        # Special detection for different categories
        has_faces, num_faces = detect_faces(file_path)
        
        # Enhanced face detection with DNN if available
        if not has_faces and has_dnn_face_detection:
            has_faces, num_faces = detect_faces_dnn(file_path)
        
        is_animal = detect_animal(decoded)
        is_food = detect_food(normalized_img, decoded)
        is_vehicle, vehicle_score = detect_vehicle(decoded, normalized_img)
        is_landscape, landscape_score = detect_landscape(normalized_img, decoded)
        
        # Initialize scores for each category with balanced base values
        scores = {
            'Humans_People': 0,
            'Animals': 0,
            'Food': 0,
            'Places_Landscapes': 0.1,  # Small base score as fallback
            'Vehicles': 0
        }
        
        # Apply specialized detections with balanced confidence
        if has_faces and num_faces > 0:
            print(f"Face detection found {num_faces} faces in the image")
            scores['Humans_People'] = 0.8 + min(num_faces * 0.01, 0.04)  # Reduced from 0.95
        
        if is_animal:
            print("Animal detected in the image")
            scores['Animals'] = 0.9
        
        if is_food:
            print("Food detected in the image")
            scores['Food'] = 0.85
            
        if is_vehicle:
            print("Vehicle detected in the image")
            scores['Vehicles'] = vehicle_score * 1.2  # Apply a boost
            
        if is_landscape:
            print("Landscape detected in the image")
            scores['Places_Landscapes'] = landscape_score * 1.2  # Apply a boost
        
        # Define keywords for each category for additional scoring
        human_keywords = [
            'person', 'man', 'woman', 'child', 'boy', 'girl', 'face', 'human',
            'people', 'crowd', 'adult', 'baby', 'toddler', 'teenager', 'athlete',
            'player', 'worker', 'student', 'teacher', 'doctor', 'nurse', 'chef'
        ]

        animal_keywords = [
            'cat', 'dog', 'bird', 'fish', 'snake', 'spider', 'insect',
            'rabbit', 'hamster', 'mouse', 'horse', 'cow', 'sheep', 'elephant',
            'bear', 'zebra', 'giraffe', 'monkey', 'fox', 'wolf', 'tiger', 'lion'
        ]

        food_keywords = [
            'pizza', 'hamburger', 'hot_dog', 'sandwich', 'ice_cream', 
            'guacamole', 'spaghetti', 'trifle', 'soup', 'bread', 'cake'
        ]

        landscape_keywords = [
            'mountain', 'beach', 'forest', 'sky', 'ocean', 'sea', 'lake', 
            'river', 'valley', 'desert', 'sunset', 'sunrise', 'landscape'
        ]

        vehicle_keywords = [
            'car', 'truck', 'bus', 'motorcycle', 'bicycle', 'train', 'boat',
            'ship', 'airplane', 'helicopter', 'vehicle'
        ]
        
        # Add keyword matching to adjust scores
        for i, (_, label, score) in enumerate(decoded):
            label = label.lower()
            score = float(score)
            
            # Apply position bias (earlier predictions count more)
            position_weight = 1.0 - (i * 0.05)  # 1.0, 0.95, 0.9, ...
            weighted_score = score * position_weight
            
            # Match keywords for all categories
            if any(keyword in label for keyword in human_keywords):
                scores['Humans_People'] += weighted_score * 0.6  # Reduced from 0.8
            
            if any(keyword in label for keyword in animal_keywords):
                scores['Animals'] += weighted_score * 0.8
                
            if any(keyword in label for keyword in food_keywords):
                scores['Food'] += weighted_score * 0.8
                
            if any(keyword in label for keyword in landscape_keywords):
                scores['Places_Landscapes'] += weighted_score * 0.7
                
            if any(keyword in label for keyword in vehicle_keywords):
                scores['Vehicles'] += weighted_score * 0.8
        
        # Apply validation checks to reduce false positives
        
        # For human detection, if no clear face detected but still high score, reduce confidence
        if scores['Humans_People'] > 0.5 and (not has_faces or num_faces == 0):
            scores['Humans_People'] *= 0.5  # Significantly reduce human score if no faces
            
        # If multiple categories have high scores, ensure we're picking correctly
        high_score_categories = [cat for cat, score in scores.items() if score > 0.6]
        if len(high_score_categories) > 1:
            # More careful tie-breaking
            for category in high_score_categories:
                # Apply special validation for each category
                if category == 'Animals' and not is_animal:
                    scores[category] *= 0.7
                elif category == 'Food' and not is_food:
                    scores[category] *= 0.7
                elif category == 'Vehicles' and not is_vehicle:
                    scores[category] *= 0.7
                elif category == 'Places_Landscapes' and not is_landscape:
                    scores[category] *= 0.7
        
        # Print the scores for debugging
        print("Category scores:")
        for category, score in scores.items():
            print(f"  {category}: {score:.4f}")
        
        # Find the category with the highest score
        if all(score < 0.3 for score in scores.values()):
            # If no clear matches, use landscape as default with moderate confidence
            print("No strong category matches found, defaulting to Places/Landscapes")
            return 'Places_Landscapes', 70.0
        else:
            best_category = max(scores, key=scores.get)
            confidence = min(scores[best_category] * 100, 99.5)  # Cap at 99.5%
            
            # Ensure minimum confidence is reasonable
            if confidence < 50:
                confidence = 65.0  # Default to moderate confidence
                
            print(f"Selected category: {best_category} with confidence {confidence:.2f}%")
            return best_category, confidence

def validate_prediction(category, confidence, file_path):
    """Validates a prediction to prevent miscategorization"""
    # If confidence is suspiciously high for certain categories, double-check
    if category == "Humans_People" and confidence > 90:
        # Double-check for actual human presence
        has_faces, _ = detect_faces(file_path)
        if not has_faces:
            # If we're highly confident it's human but no faces detected, reduce confidence
            confidence = 70
            # Check if we should recategorize
            img = image.load_img(file_path, target_size=(224, 224))
            img_array = image.img_to_array(img) / 255.0
            
            # Check for animal features
            alt_category, alt_confidence = predict_image_with_fallback(file_path)
            if alt_category != "Humans_People" and alt_confidence > 60:
                return alt_category, alt_confidence
    
    return category, confidence

def predict_image(file_path):
    """Predict image category using trained model or fallback with validation"""
    try:
        # Preprocess the image
        if using_custom_model:
            img_array = preprocess_image(file_path)
            
            # Get prediction from custom model
            predictions = model.predict(img_array)
            pred_class = np.argmax(predictions[0])
            confidence = float(predictions[0][pred_class])
            
            # Get category
            category = CATEGORIES[pred_class]
            return format_category_name(category), round(confidence * 100, 2)
        else:
            # Use the fallback method that leverages specialized detection
            category, confidence = predict_image_with_fallback(file_path)
            
            # Validate the prediction
            category, confidence = validate_prediction(category, confidence, file_path)
            
            return format_category_name(category), round(confidence, 2)
    except Exception as e:
        print(f"Error predicting image: {e}")
        return "Unknown", 0.0

def allowed_file(filename):
    """Check if file has an allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in {'png', 'jpg', 'jpeg', 'gif', 'webp'}


# Add this function to save images to category folders
def save_to_category_folder(source_path, category, filename):
    """Save the image to appropriate category folder"""
    # Get the raw category name without formatting
    raw_category = category.replace('/', '_')

    # Make sure the category folder exists
    category_dir = os.path.join(app.config['CATEGORIES_FOLDER'], raw_category)
    os.makedirs(category_dir, exist_ok=True)

    # Define destination path
    dest_path = os.path.join(category_dir, filename)

    # Copy the file
    try:
        shutil.copy2(source_path, dest_path)
        print(f"Image saved to category folder: {dest_path}")
        return True
    except Exception as e:
        print(f"Error saving to category folder: {e}")
        return False


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def upload_file():
    results = []
    files = request.files.getlist('files')

    for file in files:
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Add small delay to prevent resource overload
            time.sleep(0.1)

            # Get prediction
            category, confidence = predict_image(filepath)

            # Save to the appropriate category folder
            raw_category = category.replace('/', '_')
            save_to_category_folder(filepath, raw_category, filename)

            # Generate URL for the image
            image_url = url_for('static', filename=f'uploads/{filename}')

            # Create result
            result = {
                'filename': filename,
                'filepath': image_url,
                'category': category,
                'confidence': confidence,
                'category_path': f'static/images/{raw_category}/{filename}'
            }
            results.append(result)

    return jsonify(results)




@app.route('/export', methods=['POST'])
def export_results():
    import csv
    from io import StringIO
    
    data = request.json
    
    # Create CSV in memory
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(['Filename', 'Category', 'Confidence'])
    
    for item in data:
        writer.writerow([item['filename'], item['category'], f"{item['confidence']}%"])
    
    return jsonify({'csv': output.getvalue()})

if __name__ == '__main__':
    app.run(debug=True)