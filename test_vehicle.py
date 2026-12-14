from app.vehicle_detection import detect_vehicle

image_path = "test_car.jpg"

result = detect_vehicle(image_path)

print(result)
