"""
Hugging Face Space entry point: ONE process serving both
  * a Gradio form at /          - for anyone, no key needed
  * the full REST API at /api   - /api/docs, /api/health, /api/model-info,
                                  /api/predict + /api/predict/batch
                                  (X-API-Key)

Both paths call the same src.inference.pipeline.run_pipeline() the API and
the 149-test suite use: same validation, same preprocessors, same model,
same decision threshold, same prediction log. The form is a UI on top of
the service, not a second implementation of it.

Files are copied here from the GitHub repository by
.github/workflows/deploy-space.yml on every green push to main.
"""

import os

# Single container, no MLflow server: the registry is a local SQLite file
# in /tmp (always writable on Spaces). Must be set before src.* is imported.
os.environ.setdefault("MLFLOW_TRACKING_URI", "sqlite:////tmp/olist_mlflow.db")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import runpy  # noqa: E402

# Hugging Face now runs free Gradio Spaces only on ZeroGPU hardware, which
# expects at least one @spaces.GPU function at startup. This service needs
# no GPU (a logistic regression on 42 features), so the declaration below
# is an empty placeholder; every prediction runs on CPU. Outside a
# ZeroGPU Space the `spaces` package is absent and this is skipped.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return None

except ImportError:
    pass

# First boot: register the model shipped in models/ (idempotent).
runpy.run_path("scripts/register_if_needed.py", run_name="__main__")

from typing import get_args  # noqa: E402

from starlette.routing import Mount  # noqa: E402

import gradio as gr  # noqa: E402

from app.main import app  # noqa: E402  - the production FastAPI app
from src.data.preprocessing import DECISION_THRESHOLD, MODEL_METADATA  # noqa: E402
from src.inference.pipeline import MODEL_VERSION, run_pipeline  # noqa: E402
from src.schemas.request_schema import (  # noqa: E402
    CustomerState,
    OrderRequest,
    OrderStatus,
)
from src.validation.data_validation import DataValidationError  # noqa: E402

TEST = MODEL_METADATA.get("test_metrics_at_threshold", {})


def predict(
    customer_state,
    order_status,
    total_price,
    total_freight,
    items_count,
    unique_products,
    unique_sellers,
    payment_count,
    max_installments,
    approval_delay_hours,
    review_score,
    customer_zip_code_prefix,
):
    total_payment = float(total_price) + float(total_freight)
    try:
        request = OrderRequest(
            customer_state=customer_state,
            order_status=order_status,
            total_price=total_price,
            total_freight=total_freight,
            total_payment=total_payment,
            avg_payment=total_payment / max(int(payment_count), 1),
            items_count=items_count,
            unique_products=unique_products,
            unique_sellers=unique_sellers,
            payment_count=payment_count,
            max_installments=max_installments,
            approval_delay_hours=approval_delay_hours,
            review_score=(
                None if review_score == "No review yet" else float(review_score)
            ),
            customer_zip_code_prefix=customer_zip_code_prefix,
        )
        prediction, probability = run_pipeline(request, source="gradio_demo")
    except (DataValidationError, ValueError) as exc:
        return {"Rejected by validation": 1.0}, f"**Input rejected:** {exc}"

    label = "Likely DELAYED" if prediction == 1 else "Likely ON TIME"
    verdict = (
        f"### {label}\n"
        f"P(delayed) = **{probability:.1%}** · decision threshold "
        f"**{DECISION_THRESHOLD:.1%}** · model `{MODEL_VERSION}`"
    )
    return {"Delayed": probability, "On time": 1 - probability}, verdict


with gr.Blocks(title="Olist Delivery Delay Predictor") as demo:
    gr.Markdown(
        "# Olist delivery delay predictor\n"
        "Estimates whether a Brazilian e-commerce order will arrive after "
        "its promised date. Same model and pipeline as the production API "
        f"([`/api/docs`](/api/docs)). Held-out test: catches "
        f"**{TEST.get('recall_delayed', 0):.0%}** of real delays, precision "
        f"**{TEST.get('precision_delayed', 0):.0%}** — details and "
        "limitations in the "
        "[GitHub repository](https://github.com/Salehmsa/olist-delay-prediction-mlops).\n\n"
        "*Known limitation, stated openly:* the review score is only known "
        "after delivery, and a missing review is strongly associated with "
        "delay in the training data - so this model is best read as a "
        "post-purchase risk score, not a pre-shipment forecast. Removing "
        "post-delivery features is the next planned change."
    )
    with gr.Row():
        with gr.Column():
            customer_state = gr.Dropdown(
                list(get_args(CustomerState)), value="RJ", label="Customer state"
            )
            order_status = gr.Dropdown(
                list(get_args(OrderStatus)), value="delivered", label="Order status"
            )
            total_price = gr.Number(value=120.0, minimum=0, label="Items price (R$)")
            total_freight = gr.Number(value=25.0, minimum=0, label="Freight (R$)")
            items_count = gr.Slider(1, 20, value=1, step=1, label="Items")
            unique_products = gr.Slider(
                1, 20, value=1, step=1, label="Distinct products"
            )
            unique_sellers = gr.Slider(1, 10, value=1, step=1, label="Distinct sellers")
        with gr.Column():
            payment_count = gr.Slider(1, 10, value=1, step=1, label="Payments")
            max_installments = gr.Slider(
                1, 24, value=1, step=1, label="Max installments"
            )
            approval_delay_hours = gr.Number(
                value=2.0, minimum=0, label="Hours from purchase to approval"
            )
            review_score = gr.Dropdown(
                ["No review yet", "1", "2", "3", "4", "5"],
                value="No review yet",
                label="Review score",
            )
            customer_zip_code_prefix = gr.Number(
                value=22000, minimum=0, precision=0, label="Customer ZIP prefix"
            )
            button = gr.Button("Predict", variant="primary")
    probabilities = gr.Label(num_top_classes=2, label="Prediction")
    verdict = gr.Markdown()

    inputs = [
        customer_state,
        order_status,
        total_price,
        total_freight,
        items_count,
        unique_products,
        unique_sellers,
        payment_count,
        max_installments,
        approval_delay_hours,
        review_score,
        customer_zip_code_prefix,
    ]
    button.click(predict, inputs, [probabilities, verdict])
    gr.Examples(
        [
            ["SP", "delivered", 89.9, 15.1, 1, 1, 1, 1, 1, 1.0, "5", 1310],
            [
                "RJ",
                "delivered",
                450.0,
                70.0,
                3,
                2,
                2,
                1,
                10,
                30.0,
                "No review yet",
                22790,
            ],
            ["BA", "delivered", 130.0, 40.0, 2, 2, 1, 2, 3, 48.0, "1", 40000],
        ],
        inputs,
        label="Try an example",
    )

# Serving. On Hugging Face, Gradio (and ZeroGPU around it) owns the server
# on port 7860 - starting a second uvicorn there fails with "address
# already in use". So Gradio launches as usual, and the production FastAPI
# app is mounted inside it under /api: same app object, same middleware,
# same routes, just prefixed (/api/docs, /api/predict, /api/health, ...).
if __name__ == "__main__":
    # ssr_mode=False: on Spaces Gradio defaults to server-side rendering
    # (GRADIO_SSR_MODE=true), which puts a Node server in front of Python
    # that only forwards Gradio's own routes - /api/* never reached FastAPI.
    demo.queue().launch(prevent_thread_lock=True, ssr_mode=False)
    # Inserted FIRST: Gradio registers catch-all page routes, and Starlette
    # serves the first route whose path matches - appended at the end,
    # /api/* would be answered by Gradio's HTML page (GET) or a 405 (POST).
    demo.server_app.router.routes.insert(0, Mount("/api", app=app))
    demo.block_thread()
