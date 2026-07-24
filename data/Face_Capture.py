import PIL
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import logging
import numpy as np
import sys,os,shutil
from torchvision import datasets , transforms
from torch.utils.data import DataLoader 
from typing import Literal,LiteralString
from pprint import pprint,pformat # Use pprint(vars())) to print all the attributes of a class
# Use pformat while assigning it to a variable
from pathlib import Path

class FaceNotFound(Exception):
    pass

logging.basicConfig(filename='pipeline_log.log',filemode='w',level=logging.DEBUG,format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)
class Face_Recog:
    def __init__(self):

        self.BaseOptions = mp.tasks.BaseOptions
        self.FaceDetector = mp.tasks.vision.FaceDetector
        self.FaceDetectorOptions  = mp.tasks.vision.FaceDetectorOptions
        self.VisionRunningMode = mp.tasks.vision.RunningMode
        self.logger = logger
        



    def _still_feed(self,img_path : str):
        

        options = self.FaceDetectorOptions(

            base_options = self.BaseOptions(model_asset_path = '/home/saumitra/Downloads/Face_Detector.task'),
            min_detection_confidence = 0.7,
            min_suppression_threshold = 0.2,
            running_mode = self.VisionRunningMode.IMAGE

        )
        
        with self.FaceDetector.create_from_options(options) as detector :
            
            try:
                load_img = mp.Image.create_from_file(img_path)
            except FileNotFoundError as e :
                self.logger.error(f"{e}")
                raise e
                

            detection_result = detector.detect(load_img)
            if detection_result and  getattr(detection_result,'detections',None):
                self.logger.info("The Model found a face")
                return detection_result
            else:
                self.logger.info("The Model failed to find a face")
                return None
            
            
    def _video_feed(self,video_path : str):

        options = self.FaceDetectorOptions(
            base_options = self.BaseOptions(model_asset_path='/home/saumitra/Downloads/Face_Detector.task'),
            min_detection_confidence = 0.7,
            min_suppression_threshold = 0.2,
            running_mode = self.VisionRunningMode.VIDEO
        )
        with self.FaceDetector.create_from_options(options) as detector:
            
            vid_capt =  cv2.VideoCapture(video_path)
 
            fps = vid_capt.get(cv2.CAP_PROP_FPS)

            if fps > 0.0 :
                frame_duration = 1000.0/fps
            else :
                frame_duration = 0.0

            current_time = 0.0
            result_list = []

            while vid_capt.isOpened() :

                success , frame = vid_capt.read()


                conv_frame = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

                mp_img = mp.Image(data=conv_frame,image_format=mp.ImageFormat.SRGB)

                detect_img  = detector.detect_for_video(mp_img,int(frame_duration))

                result_list.append(detect_img)

                current_time += frame_duration

                
            
            vid_capt.release()
            cv2.destroyAllWindows()

        return result_list
    
    def _live_cam_feed(self):

        from mediapipe.tasks.python.vision.face_detector import FaceDetectorResult 
        result_array = []

        def print_result(result : mp.tasks.vision.FaceDetectorResult , output : mp.Image , timestamp_ins : int): # type: ignore

           
            if result:
                print("Face detected")
                result_array.append(result)

            else:
                print("No faces detected")
                

        options = self.FaceDetectorOptions(
            base_options = self.BaseOptions(model_asset_path='/home/saumitra/Downloads/Face_Detector.task'),
            min_detection_confidence = 0.7,
            min_suppression_threshold = 0.2,
            running_mode = self.VisionRunningMode.LIVE_STREAM,
            result_callback = print_result
        )

        FaceDetectorResult = mp.tasks.vision

        with self.FaceDetector.create_from_options(options) as detector :

            stream_capt = cv2.VideoCapture(0)

            fps = stream_capt.get(cv2.CAP_PROP_FPS) #CAP_PROP_FPS is than .get(5) cause its more readable an users dont have
            # have to acces the documentation to see what 5 indicates
            # and if they ever decide to change the hardocoded value of fps to some other no like 7 , .get(05) will
            # get me something else 

            if fps > 0.0 :
                time_stamp = 1.0/fps
            else:
                time_stamp = 0.0

            

            while stream_capt.isOpened():

                success , frame = stream_capt.read()

                if not success :
                    self.logger.error(IOError("Could not open the live cam feed"))
                    break

                conv_frame = cv2.cvtColor(frame , cv2.COLOR_BGR2RGB)

                media_frame = mp.Image(data=conv_frame,image_format=mp.ImageFormat.SRGB)

                detector.detect_async(media_frame,time_stamp)


class Transformer:

    def __init__(self,face_detection : list ,img : PIL.Image):
        self.face_detection = face_detection
        self.img = PIL.Image.open(img)


    # To get facial coordinates (No need to convert [Not Normalised]!)
    @property
    def _get_face_coordinate(self):
        
        res = self.face_detection.detections
    
        face_coordinate_list = []
        length_of_input = len(res)
        for detection in range(length_of_input):
            bbox = res[detection].__getattribute__('bounding_box')
        
            mp_x = bbox.origin_x
            mp_y = bbox.origin_y
            mp_w = bbox.width
            mp_h = bbox.height
            left = int(mp_x)
            upper = int(mp_y)
            right = int(mp_x + mp_w)
            lower = int(mp_y + mp_h)

            
            face_coordinate_list.append((left, upper, right, lower))
    
        return face_coordinate_list
    
        
    # Clip faces from the images and use dataloader to load the image
    
    def clip_image(self, folder_path: LiteralString, img_format: Literal['jpg', 'jpeg', 'png', 'webp', 'avif', 'heic', 'gif', 'bmp', 'tiff']):
        
        try :
        
            entry = os.listdir(folder_path)
            if len(entry) !=0:
                print("The folder is not empty choose another folder , choose another folder")
            else:
                pass
                
        except Exception as e:
            os.mkdir(folder_path)
        
        finally:
            coord_list_index = 0
            for coordinates in self._get_face_coordinate:

                cropped_img = self.img.crop(box = coordinates)
                
                img_path = os.path.join(folder_path,f"{coord_list_index}.{img_format}")
                coord_list_index +=1 
                cropped_img.save(img_path , format = img_format)
        
    def transform(self):

        img_folder = '/home/saumitra/Music/DeepFakeDetection/Cropped_Image_Folder'
        dataset = DataLoader(img_folder)
        


if __name__ == '__main__':
    face_recog = Face_Recog()
    logger.info(pformat(face_recog._video_feed('/home/saumitra/Downloads/7580478-uhd_2160_4096_25fps.mp4')))
    
    
        
        
    




            

        



        



                
            

            

        
                

            
            



    