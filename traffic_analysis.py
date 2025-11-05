import argparse
import numpy as np
import cv2
from typing import List, Dict, Set
import supervision as sv
from ultralytics import YOLO

ZONE_IN_POLYGONS = [
    np.array([[506, 310], [643, 181], [786, 275], [601, 475]]),          # top-left incoming
    np.array([[1105, 81], [1288, 199], [1194, 322], [1014, 208]]),       # top-right incoming
    np.array([[428, 677], [523, 814], [691, 696], [565, 541]]),          # bottom-left incoming
    np.array([[1406, 694], [1265, 882], [1173, 751], [1319, 590]]),      # bottom-right incoming
]

ZONE_OUT_POLYGONS = [
    np.array([[700, 134], [847, 42], [824, 243], [1008, 77]]),           # top-left outgoing
    np.array([[1327, 238], [1431, 399], [1336, 533], [1255, 340]]),      # top-right outgoing
    np.array([[588, 855], [759, 894], [749, 760], [875, 842]]),          # bottom-left outgoing
    np.array([[1223, 898], [1124, 799], [965, 864], [1055, 899]]),       # bottom-right outgoing
]

class DetectionsManager:

    def __init__(self) -> None:
        self.tracker_id_to_zone_id: Dict[int , int] = {}
        self.recorded_paths: Dict[int , Dict[int,Set]]={}

    def update(self, detections: sv.Detections,
    detections_zones_in : List[sv.Detections],
    detections_zones_out :List[sv.Detections]
    ) -> sv.Detections:
        for zone_in_id , detections_zone_in in enumerate(detections_zones_in):
            for tracker_id in detections_zone_in.tracker_id:
                self.tracker_id_to_zone_id.setdefault(tracker_id , zone_in_id)

        for zone_out_id , detections_zone_out in enumerate(detections_zones_out):
            for tracker_id in detections_zone_out.tracker_id:
                if tracker_id in self.tracker_id_to_zone_id:
                    zone_in_id = self.tracker_id_to_zone_is[tracker_id]
                    self.recorded_paths.setdefault(zone_out_id , {})
                    self.recorded_paths[zone_out_id][zone_in_id].add(tracker_id)

        if len(detections.tracker_id) == 0:
            return detections

        detections.class_id = np.vectorize(
            lambda x: self.tracker_id_to_zone_id.get(x,-1))(detections.tracker_id)
        detections = detections[detections.class_id != -1]
        return detections       

def initiate_polygon_zones(
    polygons: List[np.ndarray],
    triggering_anchors: tuple = (sv.Position.CENTER,)
) -> List[sv.PolygonZone]:
    return [
        sv.PolygonZone(
            polygon=polygon,
            triggering_anchors=triggering_anchors
        )
        for polygon in polygons
    ]

class VideoProcessor:
    def __init__(
        self,
        source_weights_path: str,
        source_video_path: str,
        target_video_path: str = None,
        confidence_threshold: float = 0.3,
        iou_threshold: float = 0.7, 
    ) -> None:

        self.source_video_path = source_video_path
        self.target_video_path = target_video_path
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold  

       
        self.video_info = sv.VideoInfo.from_video_path(video_path=self.source_video_path)

        self.zones_in = initiate_polygon_zones(
            polygons=ZONE_IN_POLYGONS,
            triggering_anchors=(sv.Position.CENTER,)
        )

        self.zones_out = initiate_polygon_zones(
            polygons=ZONE_OUT_POLYGONS,  
            triggering_anchors=(sv.Position.CENTER,)
        )

        self.model = YOLO(source_weights_path)
        self.tracker = sv.ByteTrack()
        self.box_annotator = sv.BoxAnnotator(thickness=4)
        self.label_annotator = sv.LabelAnnotator(text_thickness=4, text_scale=2)
        self.trace_annotator = sv.TraceAnnotator(thickness=2 , trace_length=10)
        self.detections_manager = DetectionsManager()
        self.colors = sv.ColorPalette.DEFAULT

    def process_video(self):
        frame_generator = sv.get_video_frames_generator(source_path=self.source_video_path)

        for frame in frame_generator:
            processed_frame = self.process_frame(frame=frame)
            cv2.imshow("frame", processed_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()

    def annotate_frame(
        self, frame: np.ndarray, detections: sv.Detections
    ) -> np.ndarray:
        annotated_frame = frame.copy()

        for i, (zone_in, zone_out) in enumerate(zip(self.zones_in, self.zones_out)):
            annotated_frame = sv.draw_polygon(
                scene=annotated_frame,
                polygon=zone_in.polygon,
                color=self.colors.colors[i]
            )
            annotated_frame = sv.draw_polygon(
                scene=annotated_frame,
                polygon=zone_out.polygon,
                color=self.colors.colors[i]
            )

        labels = [
            f"#{tracker_id}"
            for tracker_id in detections.tracker_id
        ]

        annotated_frame = self.box_annotator.annotate(
            scene=annotated_frame, detections=detections  
        )
        annotated_frame = self.label_annotator.annotate(
            scene=annotated_frame, detections=detections ,labels=labels  
        )
        annotated_frame = self.trace_annotator.annotate(
            scene=annotated_frame,detections=detections
        )


        return annotated_frame

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
   
        result = self.model(frame, verbose=False, conf=self.confidence_threshold, iou=self.iou_threshold)[0]
        detections = sv.Detections.from_ultralytics(result)
        detections = self.tracker.update_with_detections(detections)

        detections_zones_in = []
        detections_zones_out=[]

        for zone_in , zone_out in zip(self.zones_in , self.zones_out):
            detections_zone_in = detections[zone_in.trigger(detections=detections)]
            detections_zones_in.append(detections_zone_in)
            detections_zone_out = detections[zone_out.trigger(detections=detections)]
            detections_zones_out.append(detections_zone_out)

        detections = self.detections_manager.update(
            detections = detections,
            detections_zones_in=detections_zones_in,
            detections_zones_out=detections_zones_out
        )


        return self.annotate_frame(frame=frame, detections=detections)  

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Traffic Flow Analysis")

    parser.add_argument(
        "--source_weights_path",
        type=str,
        required=True,
        help="Path to model weights (YOLO etc.)"
    )

    parser.add_argument(
        "--source_video_path",
        type=str,
        required=True,
        help="Path to the input video file"
    )

    parser.add_argument(
        "--target_video_path",
        type=str,
        default=None,
        help="Where to save the output annotated video"
    )

    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.3,
        help="Minimum confidence for detections"
    )

    parser.add_argument(
        "--iou_threshold",
        type=float,
        default=0.7,
        help="IOU threshold for object filtering"
    )

    args = parser.parse_args()

    processor = VideoProcessor(
        source_weights_path=args.source_weights_path,
        source_video_path=args.source_video_path,
        target_video_path=args.target_video_path,
        confidence_threshold=args.confidence_threshold,
        iou_threshold=args.iou_threshold
    )

    processor.process_video()
