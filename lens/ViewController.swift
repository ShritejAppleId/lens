import UIKit
import AVKit
import Vision

class ViewController: UIViewController, AVCaptureVideoDataOutputSampleBufferDelegate {

    // UI element to display the classification result
    let label: UILabel = {
        let lbl = UILabel()
        lbl.translatesAutoresizingMaskIntoConstraints = false
        lbl.textColor = .white
        lbl.backgroundColor = UIColor.black.withAlphaComponent(0.5)
        lbl.textAlignment = .center
        lbl.font = UIFont.boldSystemFont(ofSize: 18)
        lbl.numberOfLines = 0
        return lbl
    }()

    private var captureSession: AVCaptureSession?
    private var previewLayer: AVCaptureVideoPreviewLayer!

    // Preloaded Vision properties
    private var visionModel: VNCoreMLModel?
    private var visionRequest: VNCoreMLRequest?

    // Flag for throttling frame processing
    private var isProcessingFrame = false

    override func viewDidLoad() {
        super.viewDidLoad()
        setupUI()
        setupCamera()
        setupVisionModel()
    }

    // Set up the prediction label on the interface
    private func setupUI() {
        view.addSubview(label)
        NSLayoutConstraint.activate([
            label.centerXAnchor.constraint(equalTo: view.centerXAnchor),
            label.bottomAnchor.constraint(equalTo: view.bottomAnchor, constant: -50),
            label.widthAnchor.constraint(equalTo: view.widthAnchor, multiplier: 0.8),
            label.heightAnchor.constraint(equalToConstant: 50)
        ])
    }

    // Configure the camera capture session and preview layer
    private func setupCamera() {
        captureSession = AVCaptureSession()
        captureSession?.sessionPreset = .medium  // Balanced performance and quality
        
        guard let captureDevice = AVCaptureDevice.default(for: .video) else {
            print("No video capture device available.")
            return
        }
        
        do {
            let input = try AVCaptureDeviceInput(device: captureDevice)
            if captureSession!.canAddInput(input) {
                captureSession!.addInput(input)
            } else {
                print("Unable to add input to the capture session.")
                return
            }
        } catch {
            print("Error setting up camera input: \(error)")
            return
        }
        
        // Set up the preview layer
        previewLayer = AVCaptureVideoPreviewLayer(session: captureSession!)
        previewLayer.frame = view.bounds
        previewLayer.videoGravity = .resizeAspectFill
        view.layer.insertSublayer(previewLayer, at: 0)
        
        // Set up video output and assign delegate
        let videoOutput = AVCaptureVideoDataOutput()
        videoOutput.videoSettings = [ (kCVPixelBufferPixelFormatTypeKey as String) : NSNumber(value: kCVPixelFormatType_32BGRA) ]
        videoOutput.setSampleBufferDelegate(self, queue: DispatchQueue(label: "videoQueue", qos: .userInitiated))
        if captureSession!.canAddOutput(videoOutput) {
            captureSession!.addOutput(videoOutput)
        } else {
            print("Unable to add video output.")
            return
        }
        
        captureSession?.startRunning()
    }
    
    // Preload the MobileNetV2 Vision model and configure the request
    private func setupVisionModel() {
        do {
            // Initialize MobileNetV2 with configuration, then get its underlying MLModel
            let mlModel = try MobileNetV2(configuration: MLModelConfiguration())
            visionModel = try VNCoreMLModel(for: mlModel.model)
            
            // Create the Vision request and configure the image crop option
            visionRequest = VNCoreMLRequest(model: visionModel!) { [weak self] request, error in
                // Ensure the flag is reset when finished
                defer { self?.isProcessingFrame = false }
                
                if let error = error {
                    print("Vision request error: \(error)")
                    return
                }
                
                guard let results = request.results as? [VNClassificationObservation],
                      let topResult = results.first else { return }
                
                // Print prediction details to the console
                let predictionText = "\(topResult.identifier) - \(String(format: "%.1f", topResult.confidence * 100))%"
                print("Prediction: \(predictionText)")
                
                // Update the label on the main thread
                DispatchQueue.main.async {
                    self?.label.text = predictionText
                }
            }
            visionRequest?.imageCropAndScaleOption = .centerCrop
        } catch {
            print("Error initializing Vision model: \(error)")
        }
    }

    // Process video frames and perform prediction
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        // Skip processing if a frame is already being handled
        if isProcessingFrame { return }
        isProcessingFrame = true
        
        // Retrieve the pixel buffer from the sample buffer
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer),
              let request = visionRequest else {
            isProcessingFrame = false
            return
        }
        
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, options: [:])
        do {
            try handler.perform([request])
        } catch {
            print("Error performing Vision request: \(error)")
            isProcessingFrame = false
        }
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        captureSession?.stopRunning()
    }
}

