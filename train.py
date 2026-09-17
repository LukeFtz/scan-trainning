#!/usr/bin/env python3

import os
from pathlib import Path

import json
from ultralytics import YOLO
import yaml
import boto3

ROOT_FOLDER = '/opt/ml/'
INPUT_PATH = 'input/'
DATA_PATH = 'data/'
CONFIG_PATH = 'config/'
OUTPUT_DATA = 'output/'
MODEL_PATH = "model/"
CHECKPOINT_PATH = "checkpoints/"
CODE_PATH = "code/"
RUN_PATH = "runs/"
DATA_CONFIGURATION = "data.yaml"
DATASET_PATH = "training/"
HYPERPARAMETERS = "hyperparameters.json"
IMAGES_VALIDATION = "datasets/images/val"
DETECT_PATH = "detect/"
EXPORT_PATH = "export/"
TRAINED_MODEL = "weights/best.pt"
LAST_MODEL = "weights/last.pt"

class YOLOSageMakerTrainer:
    def __init__(self):
        self.setup_paths()

        self.hyperparams=None
        self.sagemaker_yaml=None
        self.trained_model=None

        self.training_results = None
        self.validation_results = None
        self.prediction_results = None

    def setup_paths(self):
        """Setup SageMaker standard paths"""
        self.input_path = Path(f"{ROOT_FOLDER}{INPUT_PATH}{DATA_PATH}")
        self.output_path = Path(f"{ROOT_FOLDER}{OUTPUT_DATA}")
        self.model_path = Path(f"{ROOT_FOLDER}{MODEL_PATH}")
        # self.model_path = Path(f"{ROOT_FOLDER}{RUN_PATH}")
        self.checkpoint_path = Path(f"{ROOT_FOLDER}{CHECKPOINT_PATH}")
        self.run_path = Path(f"{ROOT_FOLDER}{RUN_PATH}")
        self.code_dir = Path(f"{ROOT_FOLDER}{CODE_PATH}")
        self.data_configuration = Path(f"{ROOT_FOLDER}{CODE_PATH}{DATA_CONFIGURATION}")
        self.dataset_path = Path(f"{ROOT_FOLDER}{INPUT_PATH}{DATA_PATH}{DATASET_PATH}")
        self.hyperparameters_path = Path(f"{ROOT_FOLDER}{INPUT_PATH}{CONFIG_PATH}{HYPERPARAMETERS}")
        self.detect_path = Path(f"{ROOT_FOLDER}{MODEL_PATH}{DETECT_PATH}")
        self.best_local_model = Path(f"{ROOT_FOLDER}{MODEL_PATH}{DETECT_PATH}{TRAINED_MODEL}")
        self.best_model = Path(f"{ROOT_FOLDER}{INPUT_PATH}{DATA_PATH}{DATASET_PATH}{MODEL_PATH}{DETECT_PATH}{TRAINED_MODEL}")
        self.last_model = Path(f"{ROOT_FOLDER}{INPUT_PATH}{DATA_PATH}{DATASET_PATH}{MODEL_PATH}{DETECT_PATH}{LAST_MODEL}")
        # self.best_model = Path(f"{ROOT_FOLDER}{RUN_PATH}{TRAINED_MODEL}")

        # Create directories if they don't exist
        self.model_path.mkdir(parents=True, exist_ok=True)
        self.output_path.mkdir(parents=True, exist_ok=True)

    
    def get_trained_model(self):
        if self.best_local_model.exists():
            self.trained_model = YOLO(str(self.best_local_model))
        elif self.best_model.exists():
            print(f"📈 Loading BEST model from: {self.best_model}")
            self.trained_model = YOLO(str(self.best_model))
            return True
        else:
            print("⚠️ Best model not found!")
            self.trained_model=None
            return False

    
    def create_best_on_s3_model(self):
        print(f"📁 Saving best on S3:")
        s3 = boto3.client('s3')
        s3.upload_file(str(self.best_local_model), 'study-datasets', f"garbage-identifier/{MODEL_PATH}{DETECT_PATH}{TRAINED_MODEL}")
    
    def create_last_on_s3_model(self, trainer):
         if (trainer.save_period > 0) and (trainer.epoch % trainer.save_period == 0):
            print(f"📁 Saving last on S3:")
            s3 = boto3.client('s3')
            s3.upload_file(str(trainer.last), 'study-datasets', f"garbage-identifier/{MODEL_PATH}{DETECT_PATH}{LAST_MODEL}")
    
    def create_results_on_s3(self):
        print(f"📁 Saving results on S3:")
        s3 = boto3.client('s3')
        _results_img=self.detect_path / 'results.png'
        _labels_img=self.detect_path / 'labels.jpg'
        _confusion_matrix_img=self.detect_path / 'confusion_matrix.png' # Validation part
        _confusion_matrix_normalized_img=self.detect_path / 'confusion_matrix_normalized.png' # Validation part
        _boxr_curve_img=self.detect_path / 'BoxR_curve.png'
        _boxpr_curve_img=self.detect_path / 'BoxPR_curve.png'
        _boxp_curve_img=self.detect_path / 'BoxP_curve.png'
        _boxf1_curve_img=self.detect_path / 'BoxF1_curve.png'
        if _results_img.exists():
            s3.upload_file(str(_results_img), 'study-datasets', f"garbage-identifier/{MODEL_PATH}{DETECT_PATH}results.png")
        if _labels_img.exists():
            s3.upload_file(str(_labels_img), 'study-datasets', f"garbage-identifier/{MODEL_PATH}{DETECT_PATH}labels.jpg")
        if _confusion_matrix_img.exists():
            s3.upload_file(str(_confusion_matrix_img), 'study-datasets', f"garbage-identifier/{MODEL_PATH}{DETECT_PATH}confusion_matrix.png")
        if _confusion_matrix_normalized_img.exists():
            s3.upload_file(str(_confusion_matrix_normalized_img), 'study-datasets', f"garbage-identifier/{MODEL_PATH}{DETECT_PATH}confusion_matrix_normalized.png")
        if _boxr_curve_img.exists():
            s3.upload_file(str(_boxr_curve_img), 'study-datasets', f"garbage-identifier/{MODEL_PATH}{DETECT_PATH}BoxR_curve.png")
        if _boxpr_curve_img.exists():
            s3.upload_file(str(_boxpr_curve_img), 'study-datasets', f"garbage-identifier/{MODEL_PATH}{DETECT_PATH}BoxPR_curve.png")
        if _boxp_curve_img.exists():
            s3.upload_file(str(_boxp_curve_img), 'study-datasets', f"garbage-identifier/{MODEL_PATH}{DETECT_PATH}BoxP_curve.png")
        if _boxf1_curve_img.exists():
            s3.upload_file(str(_boxf1_curve_img), 'study-datasets', f"garbage-identifier/{MODEL_PATH}{DETECT_PATH}BoxF1_curve.png")
    
    def create_exported_on_s3(self, exported):
        _name = Path(exported).name
        print(f"📁 Saving exported on S3: {_name}")
        s3 = boto3.client('s3')
        s3.upload_file(exported, 'study-datasets', f"garbage-identifier/{MODEL_PATH}{EXPORT_PATH}{_name}")


    def load_hyperparameters(self):
        """Load hyperparameters from SageMaker"""
        try:
            with open(self.hyperparameters_path, 'r') as f:
                hyperparams = json.load(f)
            self.hyperparams=hyperparams
            print(f"✅ Loaded hyperparameters: {hyperparams}")
        except FileNotFoundError:
            print("⚠️  No hyperparameters file found, using defaults")
            self.hyperparams={}
    
    def setup_dataset_paths(self):
        print(f"🔍 Looking for data.yaml at: {self.data_configuration}")
        
        if not self.data_configuration.exists():
            print(f"❌ data.yaml not found in code directory")
            # List what's actually in the code directory
            print(f"📁 Contents of {self.code_dir}:")
            for item in self.code_dir.iterdir():
                print(f"  - {item.name}")
            return
        print(f"✅ Found data.yaml in code directory")

        # Load original config
        with open(self.data_configuration, 'r') as f:
            data_yaml_config = yaml.safe_load(f)

        print(f"📄 Original data.yaml config: {data_yaml_config}")

        data_yaml_config['path'] = str(self.dataset_path)  # Point to SageMaker data directory
        data_yaml_config['train'] = 'images/train'   # Relative to path
        data_yaml_config['val'] = 'images/val'       # Relative to path

        # Save updated config
        updated_yaml = self.code_dir / 'data_sagemaker.yaml'
        with open(updated_yaml, 'w') as f:
            yaml.dump(data_yaml_config, f, default_flow_style=False)

        print(f"✅ Updated config: {data_yaml_config}")
        print(f"💾 Saved to: {updated_yaml}")

        # Verify the actual paths exist
        train_path = self.dataset_path / 'images' / 'train'
        val_path = self.dataset_path / 'images' / 'val'
        
        self.sagemaker_yaml=updated_yaml
        print(f"\n🔍 Verifying paths:")
        print(f"Train path: {train_path} ({'✅' if train_path.exists() else '❌'})")
        print(f"Val path: {val_path} ({'✅' if val_path.exists() else '❌'})")

    def train_model(self):
        print("🚀 Starting YOLO Training with Custom Dataset")
        
        # self.setup_paths()
        # self.load_hyperparameters()

        # Initialize YOLO
        model_size = self.hyperparams.get('model_size', 'yolov8n.pt')
        print(f"🤖 Loading YOLO model: {model_size}")
        
        # Check for existing checkpoint to resume from
        if self.last_model.exists():
            print(f"Resuming from: {self.last_model}")
            model = YOLO(str(self.last_model))
        else:
            print("Starting fresh training")
            model = YOLO(model_size)


        model.add_callback("on_model_save", self.create_last_on_s3_model)
        
        # Train with your updated data.yaml
        print("🏋️ Starting training...")
        results = model.train(
            data=self.sagemaker_yaml,
            epochs=int(self.hyperparams.get('epochs', 100)),
            batch=int(self.hyperparams.get('batch_size', 16)),
            imgsz=int(self.hyperparams.get('img_size', 640)),
            patience=int(self.hyperparams.get('patience', 30)),
            lr0=float(self.hyperparams.get('learning_rate', 0.01)),
            optimizer=str(self.hyperparams.get('optimizer', 'SGD')),
            cos_lr=bool(self.hyperparams.get('cos-lr', True)),
            device=int(self.hyperparams.get('device', 0)),
            cache=str(self.hyperparams.get('cache', 'ram')),
            workers=int(self.hyperparams.get('workers', 4)),
            # project=self.run_path,
            project=self.model_path,
            name='detect',
            exist_ok=True,
            save=True,
            resume=True,
            save_period=10,
            verbose=True
        )

        self.create_best_on_s3_model()
        print("✅ Saved on s3!")
        self.get_trained_model()

        self.create_results_on_s3()

        self.training_results = results
        print("✅ Training completed!")
        

    def validate_model(self):
        """Run validation on trained model"""
        self.get_trained_model()

        if not self.trained_model:
            print("❌ No trained model available for validation")
            return None
        
        print("📊 Running validation...")
        val_results = self.trained_model.val()
        
        # Print and save results
        if val_results.box:
            metrics = {
                'map50': float(val_results.box.map50),
                'map': float(val_results.box.map),
                'precision': float(val_results.box.mp),
                'recall': float(val_results.box.mr)
            }
            
            print(f"📈 Validation Results:")
            for key, value in metrics.items():
                print(f"  {key}: {value:.4f}")
            
            # Save metrics to output
            metrics_file = self.output_path / 'metrics.json'
            with open(metrics_file, 'w') as f:
                json.dump(metrics, f, indent=2)
        
        self.create_results_on_s3()
        self.validation_results = val_results


    def predict_on_validation_set(self):
        """Run predictions on validation set"""
        self.get_trained_model()

        if not self.trained_model:
            print("❌ No trained model available for prediction")
            return None
        
        print("🔮 Running predictions on validation set...")
        
        # Get validation images path
        val_images_path = self.dataset_path / 'images' / 'val'
        
        if not val_images_path.exists():
            print(f"❌ Validation images not found at: {val_images_path}")
            return None
        
        # Create predictions output directory
        predictions_dir = self.output_path / 'predictions'
        predictions_dir.mkdir(parents=True, exist_ok=True)
        
        # Run predictions
        results = self.trained_model.predict(
            source=str(val_images_path),
            save=True,
            save_txt=True,
            save_conf=True,
            project=str(predictions_dir),
            name='predictions',
            exist_ok=True
        )
        
        print(f"✅ Predictions saved to: {predictions_dir / 'val_predictions'}")
        
        # Save prediction summary
        prediction_summary = {
            'total_images': len(results),
            'predictions_path': str(predictions_dir / 'val_predictions'),
            'model_used': str(self.model_path / 'detect' / 'weights' / 'best.pt')
        }
        
        summary_file = predictions_dir / 'prediction_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(prediction_summary, f, indent=2)
        
        self.prediction_results=results
    
    def export_model(self):
        """Export trained model to various formats"""
        self.get_trained_model()

        if not self.trained_model:
            print("❌ No trained model available for export")
            return {}
        
        # formats = ['onnx', 'tflite','litert']
        formats = ['onnx', 'litert']
        
        print(f"📦 Exporting model to formats: {formats}")
        
        export_dir = self.output_path / 'exported_models'
        export_dir.mkdir(parents=True, exist_ok=True)
        
        exported_files = {}
        
        for format_name in formats:
            try:
                print(f"  Exporting to {format_name.upper()}...")
                
                exported_path = self.trained_model.export(
                    format=format_name,
                    imgsz=int(self.hyperparams.get('img_size', 640))
                )
                
                # Copy exported file to output directory
                if exported_path and Path(exported_path).exists():
                    self.create_exported_on_s3(exported_path)
                    print(f"  ✅ {format_name.upper()} exported to s3 with success")
                else:
                    print(f"  ❌ Failed export path does not exists")
                
            except Exception as e:
                print(f"  ❌ Failed to export {format_name}: {str(e)}")
        
        # Save export summary
        export_summary = {
            'exported_formats': list(exported_files.keys()),
            'exported_files': exported_files,
            'original_model': str(self.model_path / 'detect' / 'weights' / 'best.pt'),
            'export_timestamp': str(Path().cwd())
        }
        
        summary_file = export_dir / 'export_summary.json'
        with open(summary_file, 'w') as f:
            json.dump(export_summary, f, indent=2)
        
        print(f"📋 Export summary saved to: {summary_file}")
        return exported_files

    def main(self):
        """Main training pipeline"""
        print("🚀 Starting YOLO Training with Custom Dataset")
        
        try:
            # Setup
            self.load_hyperparameters()
            self.setup_dataset_paths()
            
            if not self.get_trained_model():
                # Train
                print("⚠️ Starting new trainnig!")
                self.train_model()
            
            # Validate
            self.validate_model()

            # Run predictions on validation set
            self.predict_on_validation_set()

            # export model
            self.export_model()
            
            print("🎉 Training pipeline completed successfully!")
            
        except Exception as e:
            print(f"❌ Training failed: {str(e)}")
            raise

if __name__ == '__main__':
    trainer = YOLOSageMakerTrainer()
    trainer.main()
