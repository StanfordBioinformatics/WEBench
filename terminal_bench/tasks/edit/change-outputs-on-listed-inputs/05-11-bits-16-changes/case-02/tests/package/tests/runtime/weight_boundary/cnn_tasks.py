"""Route learned image-function transport and heterogeneous transfer."""
from . import cnn_common


def _backend(category):
    if category=="transport":
        from . import cnn_transport
        return cnn_transport
    if category=="transfer":
        from . import cnn_transfer
        return cnn_transfer
    raise ValueError("unknown learned-CNN family")


def generate(category,seed,level=1):return _backend(category).generate(category,seed,level)
public_task=cnn_common.public_task
source_arrays=cnn_common.source_arrays
solution_shapes=cnn_common.solution_shapes
from_solution=cnn_common.from_solution
validate_submission=cnn_common.validate_submission
def forward_query(task,model,x,submission=None):return _backend(task["category"]).forward_query(task,model,x,submission)
def oracle_recipe(task):return _backend(task["category"]).oracle_recipe(task)
def evaluate(task,submission):return _backend(task["category"]).evaluate(task,submission)


def validate_forward_inputs(task,inputs):
    cnn_common.input_images(task,inputs) # pure image construction/lookup, never a neural execution
    return inputs
