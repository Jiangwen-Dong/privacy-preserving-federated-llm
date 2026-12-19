"""Exercise Flower's three-client SecAgg+ protocol with generated vectors in one process."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from flwr.client.mod.secure_aggregation import secaggplus_mod
from flwr.common import (Code, ConfigRecord, Context, FitRes, Message, RecordDict, Status,
                         ndarrays_to_parameters, parameters_to_ndarrays)
from flwr.common import recorddict_compat as compat
from flwr.server.client_manager import SimpleClientManager
from flwr.server.strategy import FedAvg
from flwr.server.workflow.secure_aggregation.secaggplus_workflow import (
    MAIN_CONFIGS_RECORD, MAIN_PARAMS_RECORD, RECORD_KEY_CONFIGS, Key, LegacyContext,
    SecAggPlusWorkflow, Stage, WorkflowKey,
)


def simulate(values, *, dropped=(), clipping_range=1., bits=20):
    """Single-process interoperability fixture. Flower implements all protocol stages."""
    dropped = set(dropped)
    if (set(values) != {1, 2, 3} or not dropped <= set(values) or len(dropped) > 2
            or bits not in (16, 20) or not 0 < clipping_range <= 1):
        raise ValueError("Expected three site vectors with at most two simulated dropouts")
    dimension = len(values[1])
    if (not dimension or any(v.shape != (dimension,) or v.dtype != np.float32
                             or not np.isfinite(v).all() or np.max(np.abs(v)) > clipping_range
                             for v in values.values())):
        raise ValueError("All site vectors must be finite aligned FP32 offsets inside the fixed range")
    clients = {i: Context(1, i, {}, RecordDict(), {}) for i in (1, 2, 3)}
    manager = SimpleClientManager()
    for i in clients:
        manager.register(SimpleNamespace(cid=str(i), node_id=i))
    context = LegacyContext(Context(1, 0, {}, RecordDict(), {}), strategy=FedAvg(fraction_fit=1.0),
                            client_manager=manager)
    zero = ndarrays_to_parameters([np.zeros(dimension, dtype=np.float32)])
    context.state[MAIN_PARAMS_RECORD] = compat.parameters_to_arrayrecord(zero, True)
    context.state[MAIN_CONFIGS_RECORD] = ConfigRecord({WorkflowKey.CURRENT_ROUND: 1})
    stages = []
    masked = []

    def fit(msg, client):
        reply = FitRes(Status(Code.OK, ""), ndarrays_to_parameters([values[client.node_id]]), 1, {})
        return Message(compat.fitres_to_recorddict(reply, True), reply_to=msg)

    def deliver(messages, *, timeout=None):
        replies = []
        for original in messages:
            msg = deepcopy(original)
            node = msg.metadata.dst_node_id
            stage = msg.content.config_records[RECORD_KEY_CONFIGS][Key.STAGE]
            if node in dropped and stage == Stage.COLLECT_MASKED_VECTORS:
                continue
            reply = secaggplus_mod(msg, clients[node], fit)
            if stage == Stage.COLLECT_MASKED_VECTORS:
                if (any(len(record) for record in reply.content.array_records.values())
                        or Key.MASKED_PARAMETERS not in reply.content.config_records[RECORD_KEY_CONFIGS]):
                    raise ValueError("Expected only masked parameter payloads in the collection stage")
                masked.append(node)
            replies.append(reply)
        stages.append(stage)
        return replies

    workflow = SecAggPlusWorkflow(num_shares=3, reconstruction_threshold=2, max_weight=1.0,
                                 clipping_range=clipping_range, quantization_range=2**bits)
    workflow(SimpleNamespace(send_and_receive=deliver), context)
    params = compat.arrayrecord_to_parameters(context.state.array_records[MAIN_PARAMS_RECORD], keep_input=True)
    observed, = parameters_to_ndarrays(params)
    if sorted(masked) != sorted(set(values) - dropped):
        raise ValueError("Unexpected participant set")
    expected = [Stage.SETUP, Stage.SHARE_KEYS, Stage.COLLECT_MASKED_VECTORS]
    if len(dropped) == 2:
        if stages != expected or not (observed == 0).all():
            raise ValueError("Expected no completed aggregation below the threshold")
        return None, {"contributors": 1, "status": "withheld"}
    if stages != [*expected, Stage.UNMASK] or observed.shape != (dimension,) or not np.isfinite(observed).all():
        raise ValueError("Incomplete secure aggregation")
    error = float(np.max(np.abs(observed - np.mean([values[i] for i in sorted(masked)], axis=0))))
    if error > 2 * clipping_range / 2**bits + 1e-7:
        raise ValueError(f"Secure mean exceeded the quantization tolerance ({error})")
    return observed.astype(np.float32), {"contributors": len(masked), "status": "mean", "max_abs_error": error}


def exercise(dimension, *, drop_count=0):
    values = {i: np.random.default_rng(i).uniform(-0.25, 0.25, dimension).astype(np.float32) for i in (1, 2, 3)}
    result, report = simulate(values, dropped=range(4 - drop_count, 4))
    if result is not None:
        print(f"{3 - drop_count}-contributor secure mean, {dimension} entries, "
              f"maximum absolute error {report['max_abs_error']:.3g}")


if __name__ == "__main__":
    exercise(134400)
    exercise(331008)
    exercise(128, drop_count=1)
    exercise(128, drop_count=2)
    print("Two-of-three threshold withheld the result after two dropouts")
