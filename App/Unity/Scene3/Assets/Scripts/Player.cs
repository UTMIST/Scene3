using Unity.Mathematics;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UIElements;

public class Player : MonoBehaviour
{
    [SerializeField]
    private float lookSensitivity;
    [SerializeField]
    private float moveSpeed;
    private InputAction moveAction;
    private InputAction lookAction;
    private const float MAX_PITCH = 89.0f;
    private float currentPitch = 0.0f;
    // Start is called once before the first execution of Update after the MonoBehaviour is created
    void Start()
    {
        moveAction = InputSystem.actions.FindAction("Move");
        lookAction = InputSystem.actions.FindAction("Look");
    }

    // Update is called once per frame
    void Update()
    {
        Vector2 moveValue = moveAction.ReadValue<Vector2>();
        Vector2 lookValue = lookAction.ReadValue<Vector2>();
        transform.Translate(Time.deltaTime * moveSpeed * new Vector3(moveValue.x, 0.0f, moveValue.y).normalized, Space.Self);

        float maxPitchChangeThisFrame = MAX_PITCH - currentPitch;
        float minPitchChangeThisFrame = -MAX_PITCH - currentPitch;

        transform.Rotate(new Vector3(0.0f, lookValue.x * lookSensitivity, 0.0f), Space.World);
        transform.Rotate(new Vector3(math.clamp(-lookValue.y * lookSensitivity, minPitchChangeThisFrame, maxPitchChangeThisFrame), 0.0f, 0.0f), Space.Self);
        currentPitch += math.clamp(-lookValue.y * lookSensitivity, minPitchChangeThisFrame, maxPitchChangeThisFrame); // Because quaternions store angles weirdly, we need to manually track our pitch to clamp the camera's rotation
    }
}
