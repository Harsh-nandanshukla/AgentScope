from database import get_session
from models import Step
import uuid
import pprint

run_id = uuid.UUID(
    "32438336-bac4-43c3-9504-e5643abc386a"
)

with get_session() as session:
    steps = (
        session.query(Step)
        .filter(Step.run_id == run_id)
        .order_by(Step.step_index)
        .all()
    )

    for step in steps:
        print("\n" + "=" * 70)
        pprint.pp(
            {
                column.name: getattr(step, column.name)
                for column in step.__table__.columns
            },
            sort_dicts=False,
        )