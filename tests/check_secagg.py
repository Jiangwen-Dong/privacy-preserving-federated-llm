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


def exercise(dimension, *, drop_count=0):
    # This fixture supplies the network and deterministic public inputs. Flower runs all four protocol stages.
    clients = {i: Context(1, i, {}, RecordDict(), {}) for i in (1, 2, 3)}
    values = {i: np.random.default_rng(i).uniform(-0.25, 0.25, dimension).astype(np.float32) for i in clients}
    manager = SimpleClientManager()
    for i in clients:
        manager.register(SimpleNamespace(cid=str(i), node_id=i))
    context = LegacyContext(Context(1, 0, {}, RecordDict(), {}), strategy=FedAvg(fraction_fit=1.0),
                            client_manager=manager)
    zero = ndarrays_to_parameters([np.zeros(dimension, dtype=np.float32)])
    context.state[MAIN_PARAMS_RECORD] = compat.parameters_to_arrayrecord(zero, True)
    context.state[MAIN_CONFIGS_RECORD] = ConfigRecord({WorkflowKey.CURRENT_ROUND: 1})
    stages = []

    def fit(msg, client):
        reply = FitRes(Status(Code.OK, ""), ndarrays_to_parameters([values[client.node_id]]), 1, {})
        return Message(compat.fitres_to_recorddict(reply, True), reply_to=msg)

    def deliver(messages, *, timeout=None):
        replies = []
        for original in messages:
            msg = deepcopy(original)
            node = msg.metadata.dst_node_id
            stage = msg.content.config_records[RECORD_KEY_CONFIGS][Key.STAGE]
            if node > 3 - drop_count and stage == Stage.COLLECT_MASKED_VECTORS:
                continue
            reply = secaggplus_mod(msg, clients[node], fit)
            if stage == Stage.COLLECT_MASKED_VECTORS:
                assert all(len(record) == 0 for record in reply.content.array_records.values())
                assert Key.MASKED_PARAMETERS in reply.content.config_records[RECORD_KEY_CONFIGS]
            replies.append(reply)
        stages.append(stage)
        return replies

    workflow = SecAggPlusWorkflow(num_shares=3, reconstruction_threshold=2, max_weight=1.0,
                                 clipping_range=1.0, quantization_range=2**20)
    workflow(SimpleNamespace(send_and_receive=deliver), context)
    params = compat.arrayrecord_to_parameters(context.state.array_records[MAIN_PARAMS_RECORD], keep_input=True)
    observed, = parameters_to_ndarrays(params)
    if drop_count == 2:
        assert Stage.UNMASK not in stages and (observed == 0).all()
        return
    assert stages == [Stage.SETUP, Stage.SHARE_KEYS, Stage.COLLECT_MASKED_VECTORS, Stage.UNMASK]
    error = float(np.max(np.abs(observed - np.mean([values[i] for i in range(1, 4 - drop_count)], axis=0))))
    assert error <= 2 / 2**20 + 1e-7, error
    print(f"{3 - drop_count}-contributor secure mean, {dimension} entries, maximum absolute error {error:.3g}")


if __name__ == "__main__":
    exercise(134400)
    exercise(331008)
    exercise(128, drop_count=1)
    exercise(128, drop_count=2)
    print("Two-of-three threshold withheld the result after two dropouts")
