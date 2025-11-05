import cv2
import supervision as sv
import numpy as np
from ultralytics import YOLO


START = sv.Point(320,0)
END = sv.Point(320,480)

def main():
    model = YOLO("yolov8l.pt")
    #annotators 
    line_zone = sv.LineZone(start = START , end = END)
    line_zone_annotator = sv.LineZoneAnnotator(thickness=2)
    box_annotator = sv.BoxAnnotator(thickness=4)
    label_annotator = sv.LabelAnnotator(text_thickness=4 , text_scale=2)

    for result in model.track(source=0 ,stream=True):
        frame = result.orig_img
        detections = sv.Detections.from_ultralytics(result)

        if result.boxes.id is not None:
            detections.tracker_id = result.boxes.id.cpu().numpy().astype(int)

        labels = [
            f"#{tracker_id} {model.model.names[class_id]} {confidence:0.2f}"
            for _, _, confidence , class_id, tracker_id, _ in detections

        ]

        #annotate
        line_zone.trigger(detections=detections)
        
        frame = box_annotator.annotate(scene = frame ,detections=detections)
        frame = label_annotator.annotate(scene = frame , detections=detections,labels = labels)
        
        line_zone_annotator.annotate(frame = frame ,line_counter = line_zone )


        cv2.imshow("yolo" , frame) 

        if(cv2.waitKey(30) == 27):
            break

    
if __name__ == "__main__":
    main()