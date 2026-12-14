
import streamlit as st
import requests
import json

from PIL import Image

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(
    page_title="Vehicle Intelligence Platform",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Vehicle Intelligence Platform")

st.write(
    "AI-powered vehicle classification, damage detection "
    "and customer intent analysis."
)

st.divider()

st.header("Vehicle Information")

col1, col2 = st.columns(2)

with col1:
    make = st.text_input(
        "Vehicle Make",
        placeholder="Honda"
    )

with col2:
    model = st.text_input(
        "Vehicle Model",
        placeholder="Amaze"
    )

st.header("Customer Request")

customer_message = st.text_area(
    "Enter customer message",
    placeholder="I want to claim insurance for my damaged car"
)

st.header("Vehicle Image")

uploaded_file = st.file_uploader(
    "Upload CCTV or vehicle image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Vehicle Image",
        width=500
    )

st.divider()

if st.button(
    "🔍 Analyze Vehicle",
    type="primary",
    use_container_width=True
):

    if not uploaded_file:
        st.error("Please upload a vehicle image.")

    elif not customer_message.strip():
        st.error("Please enter customer message.")

    elif not make.strip() or not model.strip():
        st.error("Please enter vehicle make and model.")

    else:

        with st.spinner("AI is analyzing your vehicle..."):

            try:

                uploaded_file.seek(0)

                files = {
                    "image": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type
                    )
                }

                data = {
                    "customer_message": customer_message,
                    "make": make,
                    "model": model
                }

                response = requests.post(
                    API_URL,
                    files=files,
                    data=data,
                    timeout=180
                )

                response.raise_for_status()

                result = response.json()

                service_record = result["service_record"]

                st.success("Vehicle analysis completed!")

                st.header("Vehicle Classification")

                vehicle_type = service_record.get(
                    "vehicle_type", {}
                )

                if isinstance(vehicle_type, dict):

                    st.metric(
                        "Vehicle Type",
                        vehicle_type.get("vehicle_type", "Unknown")
                    )

                    st.metric(
                        "Confidence",
                        f"{vehicle_type.get('confidence', 0) * 100:.2f}%"
                    )

                st.header("Damage Detection")

                damage = service_record.get(
                    "detected_damage", []
                )

                if damage:

                    for item in damage:
                        st.write(
                            f"**{item.get('damage_type', 'Unknown')}** "
                            f"- Confidence: "
                            f"{item.get('confidence', 0) * 100:.2f}%"
                        )

                else:
                    st.info(
                        "No damage detected. This does not confirm "
                        "that the vehicle is damage-free."
                    )

                st.header("Customer Intent")

                customer = service_record.get(
                    "customer_information", {}
                )

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Intent",
                        customer.get(
                            "customer_intent", "Unknown"
                        )
                    )

                with col2:
                    st.metric(
                        "Intent Confidence",
                        f"{customer.get('intent_confidence', 0) * 100:.2f}%"
                    )

                st.header("Vehicle Metadata")

                st.json(
                    service_record.get(
                        "vehicle_information", {}
                    )
                )

                st.header("Service Priority")

                priority = service_record.get(
                    "service_priority", "unknown"
                )

                if priority == "high":
                    st.error(f"Priority: {priority.upper()}")

                elif priority == "medium":
                    st.warning(f"Priority: {priority.upper()}")

                else:
                    st.success(f"Priority: {priority.upper()}")

                st.write(
                    "Record Status:",
                    service_record.get(
                        "service_record_status", "unknown"
                    )
                )

                st.header("Complete Vehicle Service Record")

                st.json(service_record)

                st.download_button(
                    "Download Service Record JSON",
                    data=json.dumps(
                        service_record,
                        indent=4
                    ),
                    file_name="vehicle_service_record.json",
                    mime="application/json"
                )

            except requests.exceptions.RequestException as error:

                st.error(
                    f"API connection failed: {error}"
                )

            except Exception as error:

                st.error(
                    f"Processing error: {error}"
                )