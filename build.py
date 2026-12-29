import importlib.util
import inspect
import sys
from unittest.mock import MagicMock

import torch.onnx

from skatzero.dmc.neural_net import DMCNet, DMCNetGrown

def export(*args, **kwargs):
    """ torch.onnx.export without the need for additional packages """
    if 'dynamo' in inspect.signature(torch.onnx.export).parameters: # Unknown before PyTorch 2.4
        kwargs['dynamo'] = False # The new exporter (default since PyTorch 2.9) needs the package onnxscript

    # Since PyTorch 2.0 the old exporter imports the package onnx, but only to search the finished model for custom functions.
    # The networks don't have any, so an empty replacement is enough.
    replace_onnx = importlib.util.find_spec('onnx') is None
    if replace_onnx:
        sys.modules['onnx'] = MagicMock()
    try:
        torch.onnx.export(*args, **kwargs)
    finally:
        if replace_onnx:
            del sys.modules['onnx']

def convert_onnx(player_id, input_size, gametype, postfix, folder='skat_lstm'):

    path = 'models/checkpoints/' + folder + '_' + gametype + '/' + str(player_id) + '_' + postfix + '.pth'
    weights = torch.load(path, map_location='cpu', weights_only=False).state_dict()
    size = DMCNetGrown.get_size(weights)
    model = DMCNetGrown(input_size, 32, width=size[0], blocks=size[1]) if size else DMCNet(input_size, 32)
    model.load_state_dict(weights)

    model.eval()

    dummy_input_obs = torch.zeros(1, input_size, requires_grad=True)
    dummy_input_history = torch.zeros(1, 10, 105, requires_grad=True)
    dummy_input_actions = torch.zeros(1, 32, requires_grad=True)

    # Export the model
    export(model,         # model being run
         (dummy_input_obs, dummy_input_history, dummy_input_actions),       # model input (or a tuple for multiple inputs)
         f"models/onnx/{gametype}_{player_id}.onnx",       # where to save the model  
         export_params=True,  # store the trained parameter weights inside the model file
         opset_version=17,    # the ONNX version to export the model to
         do_constant_folding=True,  # whether to execute constant folding for optimization
         input_names = ['obs', 'history', 'actions'],   # the model's input names
         output_names = ['output'], # the model's output names
         dynamic_axes={'obs' : {0 : 'batch_size'}, 'history' : {0 : 'batch_size'}, 'actions' : {0 : 'batch_size'},    # variable length axes
                                'output' : {0 : 'batch_size'}}) 
    print(" ")
    print('Model has been converted to ONNX')

if __name__ == "__main__":
    convert_onnx(0, 555, 'D', '17170')
    convert_onnx(1, 573, 'D', '17200')
    convert_onnx(2, 573, 'D', '17200')

    convert_onnx(0, 555, 'G', '14630')
    convert_onnx(1, 573, 'G', '14630')
    convert_onnx(2, 573, 'G', '14630')

    for i, x in enumerate([314, 364, 364]):
        convert_onnx(i, x, 'N', '5130')
