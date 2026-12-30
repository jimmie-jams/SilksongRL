using UnityEngine;
using UnityEngine.Rendering;


namespace SilksongRL
{
    /// <summary>
    /// Captures the game screen, downsizes it, and converts to greyscale for visual observations.
    /// Excludes UI elements entirely. Supports cropping margins to focus on specific screen regions.
    /// Slightly less performant than ScreenCaptureOld but no UI is worth the trade-off, I believe.
    /// Note that unlike the previous implementation, this one latches onto the main camera so the 
    /// camera MUST have loaded before trying to init this.
    /// </summary>
    public class ScreenCapture
    {
        private RenderTexture preUIRenderTexture;
        private RenderTexture downsizeRenderTexture;
        private Texture2D downsizedTexture;
        private CommandBuffer captureCommand;
        private Camera gameCamera;
        
        private int targetWidth;
        private int targetHeight;
        
        private int cropTop;
        private int cropBottom;
        private int cropLeft;
        private int cropRight;
        
        private int lastScreenWidth;
        private int lastScreenHeight;
        
        private float[] cachedObservation;
        private float[] greyscaleBuffer;

        /// <summary>
        /// If true, each observation pixel averages the screen area it covers. If false, it samples
        /// only the few screen pixels at its centre, so small things can vanish. Checkpoints trained
        /// on those frames, like Lace 2's, need it left off.
        /// </summary>
        public bool SmoothDownscale { get; set; }

        private const float LUM_R = 0.2126f / 255f;
        private const float LUM_G = 0.7152f / 255f;
        private const float LUM_B = 0.0722f / 255f;


        public ScreenCapture(int width = 84, int height = 84, int cropT = 0, int cropB = 0, int cropL = 0, int cropR = 0)
        {
            targetWidth = width;
            targetHeight = height;
            cropTop = cropT;
            cropBottom = cropB;
            cropLeft = cropL;
            cropRight = cropR;
            
            Initialize();
        }

        private void Initialize()
        {
            gameCamera = Camera.main;
            if (gameCamera == null)
            {
                RLManager.StaticLogger?.LogError("[ScreenCapture] No main camera found!");
                return;
            }
            
            downsizedTexture = new Texture2D(targetWidth, targetHeight, TextureFormat.RGB24, false);
            downsizeRenderTexture = new RenderTexture(targetWidth, targetHeight, 0, RenderTextureFormat.ARGB32);
            downsizeRenderTexture.filterMode = FilterMode.Bilinear;
            greyscaleBuffer = new float[targetWidth * targetHeight];
            
            CreateScreenRenderTexture(Screen.width, Screen.height);
            
            SetupCommandBuffer();
        }

        private void CreateScreenRenderTexture(int width, int height)
        {
            if (preUIRenderTexture != null)
            {
                preUIRenderTexture.Release();
                Object.Destroy(preUIRenderTexture);
            }
            
            preUIRenderTexture = new RenderTexture(width, height, 0, RenderTextureFormat.ARGB32);
            preUIRenderTexture.filterMode = FilterMode.Bilinear;
            lastScreenWidth = width;
            lastScreenHeight = height;
        }

        private void SetupCommandBuffer()
        {
            if (gameCamera == null) return;
            
            if (captureCommand != null)
            {
                gameCamera.RemoveCommandBuffer(CameraEvent.AfterEverything, captureCommand);
                captureCommand.Dispose();
            }
            
            captureCommand = new CommandBuffer { name = "PreUICapture" };
            captureCommand.Blit(BuiltinRenderTextureType.CameraTarget, preUIRenderTexture);
            gameCamera.AddCommandBuffer(CameraEvent.AfterEverything, captureCommand);
        }

        public int Width => targetWidth;
        public int Height => targetHeight;
        public (int top, int bottom, int left, int right) CropMargins => (cropTop, cropBottom, cropLeft, cropRight);

        /// <summary>
        /// Update crop margins at runtime. Takes effect on next capture.
        /// </summary>
        public void SetCropMargins(int top, int bottom, int left, int right)
        {
            cropTop = top;
            cropBottom = bottom;
            cropLeft = left;
            cropRight = right;
        }

        /// <summary>
        /// Captures greyscale observation. Call after rendering (e.g., in coroutine after WaitForEndOfFrame).
        /// </summary>
        public float[] CaptureGreyscale()
        {
            if (gameCamera == null || preUIRenderTexture == null) return null;
            
            if (Screen.width != lastScreenWidth || Screen.height != lastScreenHeight)
            {
                CreateScreenRenderTexture(Screen.width, Screen.height);
                SetupCommandBuffer();
            }
            
            int screenW = Screen.width;
            int screenH = Screen.height;
            int croppedWidth = screenW - cropLeft - cropRight;
            int croppedHeight = screenH - cropTop - cropBottom;
            
            if (croppedWidth <= 0 || croppedHeight <= 0)
            {
                RLManager.StaticLogger?.LogError($"[ScreenCapture] Invalid crop dimensions: {croppedWidth}x{croppedHeight}");
                return null;
            }
            
            RenderTexture previous = RenderTexture.active;

            // Crop and downscale entirely on the GPU (no full-screen ReadPixels or per-frame Texture2D).
            Vector2 cropScale = new Vector2((float)croppedWidth / screenW, (float)croppedHeight / screenH);
            Vector2 cropOffset = new Vector2((float)cropLeft / screenW, (float)cropBottom / screenH);

            if (SmoothDownscale)
                BlitAveraged(preUIRenderTexture, croppedWidth, croppedHeight, cropScale, cropOffset);
            else
                Graphics.Blit(preUIRenderTexture, downsizeRenderTexture, cropScale, cropOffset);

            RenderTexture.active = downsizeRenderTexture;
            downsizedTexture.ReadPixels(new Rect(0, 0, targetWidth, targetHeight), 0, 0);

            RenderTexture.active = previous;

            return ToGreyscaleArray(downsizedTexture);
        }

        /// <summary>
        /// Downsizes by halving on the GPU while an axis stays at least the target size, then blits
        /// the rest of the way. A bilinear blit to exactly half averages each 2x2 block, so every
        /// screen pixel counts, unlike one blit straight down, which samples a few per output pixel.
        /// The first blit also applies the crop UV scale/offset.
        /// </summary>
        private void BlitAveraged(Texture source, int width, int height, Vector2 cropScale, Vector2 cropOffset)
        {
            RenderTexture half = null;
            bool first = true;
            while (width / 2 >= targetWidth || height / 2 >= targetHeight)
            {
                if (width / 2 >= targetWidth)
                    width /= 2;
                if (height / 2 >= targetHeight)
                    height /= 2;

                RenderTexture next = RenderTexture.GetTemporary(width, height, 0, RenderTextureFormat.ARGB32);
                next.filterMode = FilterMode.Bilinear;
                if (first)
                {
                    Graphics.Blit(source, next, cropScale, cropOffset);
                    first = false;
                }
                else
                {
                    Graphics.Blit(source, next);
                }
                if (half != null)
                    RenderTexture.ReleaseTemporary(half);
                source = half = next;
            }

            if (first)
                Graphics.Blit(source, downsizeRenderTexture, cropScale, cropOffset);
            else
                Graphics.Blit(source, downsizeRenderTexture);
            if (half != null)
                RenderTexture.ReleaseTemporary(half);
        }

        private float[] ToGreyscaleArray(Texture2D texture)
        {
            var raw = texture.GetRawTextureData<byte>();
            int count = targetWidth * targetHeight;

            for (int i = 0, b = 0; i < count; i++, b += 3)
            {
                greyscaleBuffer[i] = raw[b] * LUM_R + raw[b + 1] * LUM_G + raw[b + 2] * LUM_B;
            }

            return greyscaleBuffer;
        }

        public (int width, int height) GetCroppedDimensions()
        {
            return (Screen.width - cropLeft - cropRight, Screen.height - cropTop - cropBottom);
        }

        public void UpdateCache()
        {
            cachedObservation = CaptureGreyscale();
        }

        public float[] GetCachedObservation()
        {
            return cachedObservation;
        }

        public void ClearCache()
        {
            cachedObservation = null;
        }

        public void Dispose()
        {
            if (gameCamera != null && captureCommand != null)
            {
                gameCamera.RemoveCommandBuffer(CameraEvent.AfterEverything, captureCommand);
            }
            
            captureCommand?.Dispose();
            
            if (preUIRenderTexture != null)
            {
                preUIRenderTexture.Release();
                Object.Destroy(preUIRenderTexture);
            }
            
            if (downsizeRenderTexture != null)
            {
                downsizeRenderTexture.Release();
                Object.Destroy(downsizeRenderTexture);
            }
            
            if (downsizedTexture != null)
            {
                Object.Destroy(downsizedTexture);
            }
        }
    }
}