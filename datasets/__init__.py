import mlconfig
from . import dataset
from datasets import collate

mlconfig.register(dataset.DatasetGenerator)
mlconfig.register(collate.SimCLRCollateFunction)
mlconfig.register(collate.BYOLCollateFunction)