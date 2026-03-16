'''function'''
# gradient in colour
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

def grad_rgb(image):
    '''return: grad_magnitudes,grad_angles,features'''
    # Calculate gradients using Sobel filter
    gradients = {}
    for i, channel in enumerate(['R', 'G', 'B']):
        gradients[f'G_{channel}_x'] = cv2.Sobel(image[:, :, i], cv2.CV_64F, 1, 0, ksize=3)
        gradients[f'G_{channel}_y'] = cv2.Sobel(image[:, :, i], cv2.CV_64F, 0, 1, ksize=3)

    # Flatten gradient information for clustering
    grad_magnitudes = np.sqrt(gradients['G_R_x']**2 + gradients['G_R_y']**2 +
                            gradients['G_G_x']**2 + gradients['G_G_y']**2 +
                            gradients['G_B_x']**2 + gradients['G_B_y']**2)
    grad_angles = np.arctan2(gradients['G_R_y'] + gradients['G_G_y'] + gradients['G_B_y'],
                            gradients['G_R_x'] + gradients['G_G_x'] + gradients['G_B_x'])
    features = np.stack((grad_magnitudes.flatten(), grad_angles.flatten()), axis=1)
    return grad_magnitudes,grad_angles,features

def highlight(image, mask, color=(255, 0, 0), thickness=2, alpha=0.2):
    def bbox_highlight(image, mask, color=(255, 0, 0), thickness=2):
        # Find the bounding box from the mask
        ys, xs = np.where(mask > 0)
        y1, y2 = ys.min(), ys.max()
        x1, x2 = xs.min(), xs.max()
        # Draw rectangle on a copy
        img_marked = image.copy()
        img_marked = cv2.rectangle(img_marked, (x1, y1), (x2, y2), color, thickness)
        return img_marked
    def overlay_highlight(image, mask, color=(255, 0, 0), alpha=0.3):
        overlay = image.copy()
        overlay[mask > 0] = (
            (1 - alpha) * overlay[mask > 0] + alpha * np.array(color)
        ).astype(np.uint8)
        return overlay
    mask=cv2.resize(mask,image.shape[1::-1],interpolation=cv2.INTER_NEAREST) if image.shape!=mask.shape else mask
    masked_image = bbox_highlight(image, mask, color, thickness)
    masked_image = overlay_highlight(masked_image, mask, color, alpha)
    return masked_image

# Function to calculate the Euclidean distance between a pixel and the cluster center
def calculate_distance(pixel, cluster_center):
    return np.linalg.norm(pixel - cluster_center)

# Perform K-means clustering on the image in HSV color space
def kmeans_clustering(image, k=5):
    pixels = image.reshape(-1, 3)  # Reshape the image into a 2D array of pixels
    kmeans = KMeans(n_clusters=k, random_state=0).fit(pixels)  # Perform clustering
    return kmeans

def kmeans_hue_clustering(hsv_image, k=5):
    """
    Performs K-means clustering on the Hue channel of the HSV image.
    
    Args:
        hsv_image (numpy.ndarray): Input HSV image.
        k (int): Number of clusters.
    
    Returns:
        KMeans: Trained KMeans model.
        numpy.ndarray: Cluster labels assigned to each pixel.
    """
    hue_values = hsv_image[:, :, 0].reshape(-1, 1)  # Extract Hue channel
    kmeans = KMeans(n_clusters=k, random_state=0, n_init=10).fit(hue_values)
    labels = kmeans.labels_.reshape(hsv_image.shape[:2])  # Reshape back to image size
    return kmeans, labels

def replace_outliers(rgb_image, labels, cluster_centers, threshold=80):
    """
    Replaces outlier pixels in each cluster with the main cluster center in RGB space,
    while keeping non-outlier pixels unchanged.
    
    Args:
        rgb_image (numpy.ndarray): Input RGB image.
        labels (numpy.ndarray): Cluster labels for each pixel.
        cluster_centers (dict): Dictionary of cluster centers in RGB space.
        threshold (float): Percentile threshold for outlier detection.
    
    Returns:
        numpy.ndarray: Image with outliers replaced but non-outlier pixels retained.
    """
    new_image = rgb_image.copy()
    k = len(cluster_centers)
    for cluster_id in range(k):
        mask = labels == cluster_id
        cluster_pixels = rgb_image[mask]
        if len(cluster_pixels) == 0:
            continue
        # Compute distances to the cluster center
        distances = cdist(cluster_pixels, [cluster_centers[cluster_id]])
        threshold_value = np.percentile(distances, threshold)
        outliers = distances.flatten() >= threshold_value
        # Replace only outliers with the cluster mean
        cluster_mean = np.mean(cluster_pixels, axis=0)
        cluster_pixels[outliers] = cluster_mean
        # Assign modified pixels back to the image
        new_image[mask] = cluster_pixels
    return new_image.astype(np.uint8)

def apply_clustering(image, k=5, return_colors=0):
    """
    Performs adaptive clustering using only the Hue channel, then replaces outliers in RGB space.
    
    Args:
        image (numpy.ndarray): Input RGB image.
        k (int): Number of clusters.
    
    Returns:
        numpy.ndarray: Processed image with outliers replaced but core values retained.
    """
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    kmeans, labels = kmeans_hue_clustering(hsv_image, k)
    # Map Hue-based clusters back to RGB for mean color computation
    cluster_rgb_centers = {}
    for cluster_id in range(k):
        mask = labels == cluster_id
        cluster_pixels = image[mask]
        if len(cluster_pixels) > 0:
            cluster_rgb_centers[cluster_id] = np.mean(cluster_pixels, axis=0)
    # Apply outlier replacement while keeping core values
    refined_image = replace_outliers(image, labels, cluster_rgb_centers)
    # Finally replace all with mean
    colors = []
    for cluster_id, color in cluster_rgb_centers.items():
        mask = labels == cluster_id
        cluster_pixels = refined_image[mask]
        color = np.mean(cluster_pixels, axis=0)
        if not np.all(color):
            continue
        print(f'layer colour: {color}')
        colors.append(color)  # Replace all pixels in cluster with its mean RGB color
        refined_image[mask] = colors[-1]
    return refined_image if not return_colors else (refined_image,np.array(colors,np.uint8))

def calculate_non_zero_area(image):
    # Optionally, threshold the image if it's not binary already
    _, binary_image = cv2.threshold(image, 1, 255, cv2.THRESH_BINARY)
    # Count non-zero pixels
    non_zero_count = np.count_nonzero(binary_image)
    return non_zero_count

def cluster_feature(image,features,n_clusters=5):
    '''features: grad_rgb()[2]
    perform  clustering wrt. features'''
    pixels = image.reshape(-1, 3); original_shape = image.shape
    # Apply k-means clustering
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=0).fit(features)
    kmeans.fit(pixels)
    # Replace each pixel with the color of its cluster center
    clustered_pixels = kmeans.cluster_centers_[kmeans.labels_]
    clustered_image = clustered_pixels.reshape(original_shape).astype(np.uint8)
    return clustered_image

def closing(segmented_image,kernel=(10,10),colour=0):
    # Perform closing operation on the segmented image
    if not colour:
        # Define a structuring element for the closing operation
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel)  # Change kernel size if needed
        closed_image = cv2.morphologyEx(segmented_image.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    else:
        unique_colors = np.unique(segmented_image.reshape(-1, segmented_image.shape[2]), axis=0)
        kernel_size = tuple(np.array(segmented_image.shape[:2]) // 20)  # Structuring element size
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
        # Perform morphological closing on each cluster separately
        closed_image = np.zeros_like(segmented_image)
        for color in unique_colors:
            mask = np.all(segmented_image == color, axis=-1).astype(np.uint8)  # Binary mask for each cluster
            closed_mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # Apply closing
            closed_image[closed_mask == 1] = color  # Reapply the original color
    return closed_image

def opening(segmented_image, kernel=(10, 10), colour=0):
    # Perform opening operation on the segmented image with similar logic as closing
    if not colour:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel)
        opened_image = cv2.morphologyEx(segmented_image.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    else:
        unique_colors = np.unique(segmented_image.reshape(-1, segmented_image.shape[2]), axis=0)
        kernel_size = tuple(kernel)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
        opened_image = np.zeros_like(segmented_image)
        for color in unique_colors:
            mask = np.all(segmented_image == color, axis=-1).astype(np.uint8)
            opened_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            opened_image[opened_mask == 1] = color
    return opened_image

def close_and_open(image,kernel = (40,40)):
    # Morphological closing operation
    closed_image = closing(image,colour=1)
    plt.imshow(closed_image)
    closed_image = opening(closed_image,kernel,colour=1)
    closed_image = closed_image.reshape((-1,3))
    pos = np.all(closed_image==[0,0,0],axis=1)
    maps = np.unique(image.reshape((-1,3)),axis=0)
    maps = maps[np.all(maps!=[0,0,0],1)]
    closed_image[pos] = [maps[(np.bitwise_not(maps==i))] if np.all(i)!=False else i for i in image.reshape((-1,3))[pos]]
    closed_image = closed_image.reshape(image.shape)
    return closed_image

def find_clusters_light(data, max_clusters=10, threshold=0.05):
    inertias = []
    for k in range(2, max_clusters + 1):
        kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=100)
        kmeans.fit(data)
        inertias.append(kmeans.inertia_)
        # Early stopping if change in inertia is below the threshold
        if len(inertias) > 1:
            relative_change = (inertias[-2] - inertias[-1]) / inertias[-2]
            if relative_change < threshold:
                return k  # Optimal number of clusters
    return max_clusters  # Return max if no optimal cluster found

def rgb_masking(image,mask,val_filtered=0):
    # Convert mask values from 0/1 to 0/255
    binary_mask = (mask * 255).astype(np.uint8) if np.max(mask)<255 else mask.astype(np.uint8)
    # Apply the mask to the RGB image
    binary_mask=cv2.resize(binary_mask,image.shape[1::-1],interpolation=cv2.INTER_NEAREST) if image.shape!=binary_mask.shape else binary_mask
    masked_image = cv2.bitwise_and(image, image, mask=binary_mask)
    if val_filtered !=0:
        masked_image[np.logical_not(binary_mask)]==np.array([val_filtered]*3)
    return masked_image

def overlay_images(bg, fg, mask = None):
    """
    Overlays hsv space im2 onto im1 where im2 has non-zero pixels.
    Args:
        im1 (np.ndarray): Background image.
        im2 (np.ndarray): Foreground image with background pixels set to zero.
        mask (np.ndarray, dtype:bool): mask if provided, else use non zero as mask.
    """
    # Ensure both images have the same dimensions
    assert bg.shape == fg.shape, "Images must have the same dimensions"
    # Create a single-channel mask where im2 is not black
    # mask = fg[:, :, 0] > 0 if mask is None else mask
    mask = mask = np.all(fg > 30, axis=2) if mask is None else mask
    # Replace pixels in im1 with im2 where mask is True
    composite = bg.copy()
    composite[mask] = fg[mask]
    return composite

def cluster2colour_layer(closed_image, colors = None, ret_color = 0):
    '''Convert clustered image to RGB layers based on unique colors'''
    if colors is None:
        unique_colors = np.unique(closed_image.reshape(-1, closed_image.shape[2]), axis=0)  # Extract unique colors
    else:
        unique_colors = colors
    cluster_layers = []
    # For each unique color, create a new layer
    for color in unique_colors:
        # Create a mask for this color
        cluster_layer = np.zeros_like(closed_image)
        mask = np.all(closed_image == color, axis=-1)  # Mask for the current color
        cluster_layer[mask] = color  # Assign the color to the mask
        cluster_layer = np.clip(cluster_layer, 0, 255).astype(np.uint8)
        cluster_layers.append(cluster_layer)
        plt.figure()
        plt.imshow(cluster_layer)
        plt.axis('off')
    return cluster_layers if not ret_color else (cluster_layers,unique_colors)

# def cluster2colour_layer(closed_image,kmeans):
#     '''hsv closed_image to rgb layers'''
#     cluster_layers = []
#     # For each cluster, create a new layer
#     for i in range((kmeans.n_clusters)): # i is an index
#         # Apply the mask to the image to zero out all other clusters
#         cluster_layer = np.zeros_like(closed_image)
#         cluster_layer[closed_image == i] = kmeans.cluster_centers_[i]  # Assign cluster center to corresponding pixels
#         cluster_layer = cv2.cvtColor(np.clip(cluster_layer, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
#         # Append the resulting cluster layer
#         cluster_layers.append(cluster_layer)
#         plt.figure()
#         plt.imshow(cluster_layer)
#         plt.axis('off')
#     return cluster_layers

def preprocess_masks(seg_res, original_image, output_format='png', filter_threshold=0.03, overlap_threshold=0.5, user=1):
    """
    Function to display all masks from segmentation results, remove noisy/overlapping masks, 
    and allow user selection of important masks.
    Parameters:
        seg_res (list): List of segmentation instances, each containing a 'segmentation' key for the mask.
        original_image (numpy array): The original image from which segmentation is derived.
        output_format (str): Format to save the output image ('png', 'jpg', etc.). Default is 'png'.
        user (int): If 1, ask user for mask selection; if 0, return the filtered masks directly. Default is 1.
    """
    original_image_shape = original_image.shape
    # Step 1: Filter out small masks
    filtered_masks = []
    for idx, instance in enumerate(seg_res):
        mask = np.array(instance['segmentation'],dtype=np.uint8)
        mask = cv2.resize(mask,image.shape[1::-1],interpolation=cv2.INTER_NEAREST) if image.shape!=mask.shape else mask
        instance['segmentation'] = mask
        mask_area = np.sum(mask)
        image_area = original_image_shape[0] * original_image_shape[1]
        if mask_area > filter_threshold * image_area:  # Keeping masks larger than 1% of the original image area
            filtered_masks.append({'index': idx, 'segmentation': mask})
    # Step 2: Remove overlapping masks
    non_overlapping_masks = []
    for i, instance in enumerate(filtered_masks):
        current_mask = instance['segmentation']
        keep_current = True
        for j, other_instance in enumerate(filtered_masks):
            if i != j:
                other_mask = other_instance['segmentation']
                # Calculate the overlap between the current mask and the other mask
                overlap_area = np.sum(current_mask & other_mask)
                current_area = np.sum(current_mask)
                other_area = np.sum(other_mask)
                # If the overlap is significant (e.g., more than 50% of the smaller mask), keep the larger mask
                if overlap_area > overlap_threshold * min(current_area, other_area):
                    if current_area < other_area:
                        keep_current = False
                        break
        if keep_current:
            non_overlapping_masks.append(instance)
    # Step 3: Display and save all remaining masks
    num_masks = len(non_overlapping_masks)
    fig, axes = plt.subplots(1, num_masks, figsize=(15, 5))
    # Ensure axes is iterable even if there's only one mask
    if num_masks == 1:
        axes = [axes]
    for idx, instance in enumerate(non_overlapping_masks):
        mask = instance['segmentation']
        axes[idx].imshow(mask, cmap='gray')
        axes[idx].set_title(f'Mask {instance["index"]}')
        axes[idx].axis('off')
    plt.tight_layout()
    output_path = f"./results/masks.{output_format}"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, format=output_format)
    plt.show()
    # Step 4: User selection of masks
    if user == 1:
        selected_indices = input("Enter the indices of masks to keep, separated by commas (or leave blank to select all): ")
        if selected_indices.strip() == '':
            selected_indices = [instance['index'] for instance in non_overlapping_masks]
        else:
            selected_indices = list(map(int, selected_indices.split(',')))
    else:
        selected_indices = [instance['index'] for instance in non_overlapping_masks]
    # Step 5: Save the selected masks as a new dictionary
    selected_masks = {instance['index']: instance['segmentation'] for instance in non_overlapping_masks if instance['index'] in selected_indices}
    return selected_masks


'''VLM'''
from dotenv import load_dotenv,find_dotenv
import os, re
import json
from IPython.display import display, Markdown, Image
import pathlib
load_dotenv(find_dotenv())
GOOGLE_API_KEY = os.environ['GOOGLE_API_KEY']
image_path = '../Image/elephant.png'
obj = 'elephant'
MODEL_ID = 'gemini-2.0-flash-exp'
re_pattern = r"``\s?(\[.*\])\s?``"
CoT_prompt = '''Given the image, please analyze it step by step and provide the following information:

1. Identify all notable objects in the image.
   - Point: List every object that contributes to the overall scene. If there are a group of instances of same class, then treat as one class (dog, human, trees, etc.).
   - Reason: Every element, including background (e.g., sky, ground, walls) and foreground (e.g., trees, people), helps form the complete picture.
   - Illustration: Imagine you are looking at a landscape painting where the sky, distant mountains, trees, and a person are all visible.

2. Consider the depth and occlusion relationships among these objects, wrt. previous results.
   - Point: Note which objects are farther away and which are closer.
   - Reason: Humans often paint by starting with the background or occluded areas because these can be inpainted more simply with fewer strokes.
   - Illustration: For example, if trees are in the foreground, parts of them might occlude the distant mountains. Painting the mountains first, with occlusions in mind, creates a simpler representation.

3. Decide on an optimal painting order for the scene, wrt previous results.
   - Point: The order should typically start with the objects that are farther away or more occluded, then move to objects in the foreground and finally the main subject.
   - Reason: Painting occluded or distant objects first allows inpainting to simplify them, while later painting closer and focal objects adds detail where needed. However, note that depth order is just one factor—if another order leads to a better painting outcome, please adjust accordingly.
   - Illustration: In a landscape, you might first paint the sky and distant mountains, then add trees and rocks, and finally paint the person or main object in fine detail.

4. Format your final answer as a JSON list with ``` delimitation.
   - Check if there are objects of same class and combine them.
   - The JSON list should reflect the sequence you determined, where the first element is painted first and the last element is painted last. Delimited by ``` enclosing the json, whitout whitespace in between.
   - Example format: ```["sky", "mountains", "trees", "person"]```

Please provide your final output as a JSON list with ``` delimitation.'''

inpaint_selection_template = lambda x: f'''Given the following list of objects extracted from an image: {str(x)} \n
In the context of painting like a human, occluded objects (or those partially hidden) \
can be inpainted first to simplify the representation, allowing them to be painted with fewer strokes \
and simpler shapes. This helps to create a cleaner background for later detailed work on the foreground or main subjects.\n
Based on this reasoning, please determine which objects from the list should be removed to recover the occluded. (until there are only one or two objects as the background)
Return your answer as a JSON list of object names. Output the json only'''

def display_response(response):
  for part in response.candidates[0].content.parts:
    if part.text is not None:
      display(Markdown(part.text))
    elif part.inline_data is not None:
      mime = part.inline_data.mime_type
      print(mime)
      data = part.inline_data.data
      display(Image(data=data))

def save_image(response, path):
  for part in response.candidates[0].content.parts:
    if part.text is not None:
      continue
    elif part.inline_data is not None:
      mime = part.inline_data.mime_type
      data = part.inline_data.data
      pathlib.Path(path).write_bytes(data)
def chat_vision(
        image_path = '../Image/elephant.png', debug = False,
        vision_prompt="""
        Given the image, provide the following information:
        - Objects in the image.
        The list is the objects for semantic segmentation, where each notable object listed here is segmented such that they add upp to the entire image. This includes the foreground and background(usually the sky, ground etc.).
        """,
        ):
    '''
    GPT vision with structured output
    Parameters:
    vision_prompt="""
        Given the image, provide the following information:
        - Objects in the image.
        The list is the objects for semantic segmentation, where each notable object listed here is segmented such that they add upp to the entire image. This includes the foreground and background(usually the sky, ground etc.).
        """,
    '''
    from langchain.chains import TransformChain
    from langchain_core.messages import HumanMessage
    from langchain_openai import ChatOpenAI
    from langchain import globals
    from langchain_core.runnables import chain
    from langchain_core.output_parsers import JsonOutputParser
    # visioin llm with structured output
    import base64
    def load_image(inputs: dict) -> dict:
        """Load image from file and encode it as base64."""
        image_path = inputs["image_path"]
    
        def encode_image(image_path):
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        image_base64 = encode_image(image_path)
        return {"image": image_base64}

    from langchain_core.pydantic_v1 import BaseModel, Field
    from typing import List

    class ImageInformation(BaseModel):
        """Information about an image."""
        objects: List[str] = Field(description="list of the notable objects in the picture")

    load_image_chain = TransformChain(
        input_variables=["image_path"],
        output_variables=["image"],
        transform=load_image
    )

    # Set verbose
    globals.set_debug(debug)

    @chain
    def image_model(inputs: dict) -> str | list[str] | dict:
        """Invoke model with image and prompt."""
        model = ChatOpenAI(temperature=0.5, model="gpt-4o-mini", max_tokens=1024)
        msg = model.invoke(
                    [HumanMessage(
                    content=[
                    {"type": "text", "text": inputs["prompt"]},
                    {"type": "text", "text": parser.get_format_instructions()},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{inputs['image']}"}},
                    ])]
                    )
        return msg.content

    parser = JsonOutputParser(pydantic_object=ImageInformation)
    def get_image_informations(image_path: str, vision_prompt = vision_prompt) -> dict:
        vision_chain = load_image_chain | image_model | parser
        return vision_chain.invoke({'image_path': f'{image_path}', 
                                    'prompt': vision_prompt})
    
    res=get_image_informations(image_path)
    return res

import PIL, google, io
from google.genai.types import Part
from google import genai
from google.genai import types
client = genai.Client(api_key=GOOGLE_API_KEY)

def generate(prompt = f"Remove {obj} from the image and recover the background.Remove {obj} from the image and recover the background. The recovered part does not need much detail as long as it approximates the texture", MODEL_ID=MODEL_ID, image_path=image_path, save_path='test.png', debug = 1):
    '''
    Gemini VLM unary call
    '''
    if image_path:
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=[
                prompt,
                PIL.Image.open(image_path)
            ],
            config=types.GenerateContentConfig(
                response_modalities=['Text', 'Image']
            )
        )
    else:
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=[
                prompt,
            ],
            config=types.GenerateContentConfig(
                response_modalities=['Text']
            )
        )
    if debug:
        display_response(response)
    save_image(response, save_path)
    return response
def create_chat(MODEL_ID=MODEL_ID,prompt = f"You are a helpful assistant"):
    """
    Gemini chats call with history
    """
    chat = client.chats.create(
        model=MODEL_ID,
        config=types.GenerateContentConfig(
            response_modalities=['Text', 'Image']
        ),
        # history=[
            # google.genai.types.UserContent(Part.from_text(prompt)),
            # google.genai.types.UserContent(Part(text=prompt)),
            # google.genai.types.UserContent(Part.from_bytes(data=open(image_path,'rb').read(), mime_type="image/png")),
            # ],
    )
    return chat
def generate_chat(chats = create_chat(), prompt = f"You are a helpful assistant"):
    '''
    chats = create_chat()
    chats=chat(chats,)
    '''
    response = chats.send_message(prompt)
    display_response(response)
    return chats
# Evaluation function: ask an LLM to assess whether the removal result is acceptable.
def evaluate_removal(object_name: str, image_path: str):
    """
    Asks the LLM to assess the removal quality of a specific object in the provided image.
    Returns True if the removal is acceptable; False otherwise.
    """
    eval_prompt = (
        f"Assess the removal quality of the object '{object_name}' in the image at '{image_path}'. "
        "Good means the removal is success, quality is ok as long as objects are not deformed and color is roughly right. Not too strict, certain blurryness is ok"
        "Respond with 'good' if acceptable, or 'bad' if it needs regeneration. Give short reasons and a prompt to improve the image generateion then."
    )
    response = generate(eval_prompt,image_path=image_path)
    return response.text

def generate_inpaint_objects(image_path=image_path):
    """
    Generate inpainting objects from an image using two prompt-based calls.
    
    1. Calls `generate(CoT_prompt, image_path=...)` to produce a first response 
       that is expected to contain a JSON array wrapped in triple backticks. 
       The function uses a regex to extract the bracketed array, then parses it 
       via `json.loads()`.
    2. Constructs a second prompt using `inpaint_selection_template(objects)` 
       (where `objects` is the array from step 1), calls `generate(...)` again, 
       and parses that final response as JSON.
    3. Returns the final parsed JSON result (likely a Python dict or list, 
       depending on the LLM’s output).

    :param image_path: Path to the image file to be processed.
    :type image_path: str
    :return: Parsed JSON from the second generation call (inpaint selection).
    :rtype: dict or list
    """
    resp = generate(CoT_prompt,image_path=image_path) # use generate direct method with CoT
    objects = re.search(r"``\s?(\[.*\])\s?``",resp.text.replace("'", '"'))
    objects = (objects.groups()[0])
    objects = json.loads(objects)
    resp = generate(inpaint_selection_template(objects),image_path=image_path)
    return json.loads(resp.text.replace("'", '"'))

# # vision
# objects = chat_vision()
# objects

# # removal
# generate(prompt = f"Remove {obj} from the image and recover the background",
#     MODEL_ID = MODEL_ID,
#     image_path = image_path,
#     save_path = 'test.png')

# # cot
# resp = generate(prompt = CoT_prompt,
#     MODEL_ID = MODEL_ID,
#     image_path = image_path,
#     save_path = 'test.png')
# objects = re.search(r"``\s?(\[.*\])\s?``",resp.text)
# objects=json.loads(objects.groups()[0])

# resp = generate(inpaint_selection_template(objects),image_path=image_path)
# objects = json.loads(resp.text)
# objects