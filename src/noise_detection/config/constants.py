from ..models.cnn import CNN
from ..models.crnn import CRNN
from ..models.dnn import DNN
from ..models.rnn import RNN

MODEL_CLASSES = (CNN, CRNN, DNN, RNN)
DEFAULT_FLAT_LABELS = ("ok", "glitch")
