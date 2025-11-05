import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv 

ZONE_POLYGON = np.array([
    [0,0],
    [1280 //2 ,0],
    [1250 //2 ,720],
    [0,720]
])

def main():
    cap = cv2.VideoCapture(0)

    model = YOLO("yolov8l.pt")
    #annotators
    box_annotator = sv.BoxAnnotator(thickness=2)
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)
    zone = sv.PolygonZone(polygon = ZONE_POLYGON)
    zone_annotator = sv.PolygonZoneAnnotator(zone = zone , color=sv.Color.RED)
   
    while True:
        ret , frame = cap.read()

        result = model(frame, agnostic_nms=True)[0]
        detections = sv.Detections.from_ultralytics(result)
        labels = [
            f"{model.model.names[class_id]} {confidence:0.2f}"
            for _, _, confidence, class_id, _, _ in detections
        ]

        #annotate and zone trigger 
        frame = box_annotator.annotate(scene=frame, detections=detections)
        frame = label_annotator.annotate(scene=frame, detections=detections, labels=labels)
        zone.trigger(detections = detections)
        frame = zone_annotator.annotate(scene = frame  )
        cv2.imshow("yolov8" , frame)

        if (cv2.waitKey(30)==27):
            break


if __name__ == "__main__":
    main()
