from src.components.model_trainer import ModelTrainer
import os
import sys
from pathlib import Path
import importlib.util
import types

project_root = Path(__file__).resolve().parents[2]
src_dir = project_root / 'src'

# Ensure the project root is on sys.path so local 'src' takes priority
# over any 'src' package installed in site-packages.
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Create a synthetic 'src' package so internal imports work when running the module directly.
src_package = types.ModuleType('src')
src_package.__path__ = [str(src_dir)]
sys.modules['src'] = src_package


def load_module_from_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

logger_module = load_module_from_file('src.logger', src_dir / 'logger.py')
exception_module = load_module_from_file('src.exception', src_dir / 'exception.py')

CustomException = exception_module.CustomException
logging = logger_module.logging

# Import AFTER path setup so the local project's src is resolved, not anaconda's.
from src.components.data_transformation import dataTransformation
from src.components.data_transformation import dataTransformationConfig

import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass

@dataclass
class DataIngestionConfig:
    train_data_path: str=os.path.join('artifact',"train.csv")
    test_data_path: str=os.path.join('artifact',"test.csv")
    raw_data_path: str=os.path.join('artifact',"data.csv")


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method and components")
        try:
            data_file = os.path.join(project_root, 'notebook', 'data', 'stud.csv')
            df = pd.read_csv(data_file)

            logging.info("Read the dataset as dataframe")

            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)

            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)

            logging.info("train test split initiated")
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False, header=True)

            logging.info("ingestion of the data is completed")

            return(
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )



        except Exception as e:
            raise CustomException(e,sys)


if __name__ == "__main__":
    obj = DataIngestion()
    train_data,test_data=obj.initiate_data_ingestion()

    data_transformation=dataTransformation()
    train_array,test_array,_=data_transformation.initiate_data_transform(train_data,test_data)

    model_trainer=ModelTrainer()
    print(model_trainer.initiate_model_trainer(train_array,test_array))