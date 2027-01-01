from ..models.ast import AST
from ..models.cnn import CNN
from ..models.crnn import CRNN
from ..models.dnn import DNN
from ..models.panns import PANNsCNN14
from ..models.rnn import RNN

MODEL_CLASSES = (CNN, CRNN, DNN, RNN, AST, PANNsCNN14)
DEFAULT_FLAT_LABELS = ("ok", "glitch")
