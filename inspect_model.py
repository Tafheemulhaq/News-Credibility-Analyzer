import pickle
import os

model_path = "models/text_pac_model.pkl"

if not os.path.exists(model_path):
    print(f"Error: Model file not found at {model_path}")
else:
    try:
        with open(model_path, 'rb') as f:
            loaded_model = pickle.load(f)
        print(f"Successfully loaded model of type: {type(loaded_model)}")
        
        # Attempt to get information about expected input if it's a scikit-learn pipeline or similar
        if hasattr(loaded_model, 'steps'): # For sklearn Pipelines
            print("Loaded model is a scikit-learn Pipeline.")
            print("Pipeline steps:")
            for name, step in loaded_model.steps:
                print(f"  - {name}: {type(step)}")
            
            # If the first step is a vectorizer, we can infer input type
            first_step_name, first_step_obj = loaded_model.steps[0]
            if 'vectorizer' in first_step_name.lower() or 'feature' in first_step_name.lower():
                print(f"  First step is likely a text vectorizer: {type(first_step_obj)}")
            
        elif hasattr(loaded_model, 'fit') and hasattr(loaded_model, 'predict'):
            print("Loaded model appears to be a scikit-learn estimator (e.g., classifier).")
            print("Further inspection would require knowing its training data preprocessing.")
        else:
            print("Loaded model is an unknown type for detailed inspection.")
            
    except Exception as e:
        print(f"Error loading or inspecting model: {e}")
