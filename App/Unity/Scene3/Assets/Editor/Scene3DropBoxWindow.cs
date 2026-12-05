using System.IO;
using UnityEditor;
using UnityEngine;

public class Scene3DropBoxWindow : EditorWindow
{
    public const string PREF_IMAGE_PATH = "Scene3_DropBox_ImagePath";
    public const string PREF_LAUNCHED_FROM_DROPBOX = "Scene3_DropBox_Launched";

    private string droppedImagePath = string.Empty;
    private Texture2D previewTexture;
    private string statusMessage = "Drag & drop a .png or .jpg room image into the box below.";

    [MenuItem("Scene3/DropBox Importer")]
    public static void ShowWindow()
    {
        Scene3DropBoxWindow window = GetWindow<Scene3DropBoxWindow>("Scene3 DropBox");
        window.minSize = new Vector2(360f, 400f);
        window.Show();
    }

    private void OnEnable()
    {
        droppedImagePath = EditorPrefs.GetString(PREF_IMAGE_PATH, string.Empty);
        if (!string.IsNullOrEmpty(droppedImagePath) && File.Exists(droppedImagePath))
        {
            LoadPreviewTexture(droppedImagePath);
        }
    }

    private void OnDisable()
    {
        if (previewTexture != null)
        {
            DestroyImmediate(previewTexture);
            previewTexture = null;
        }
    }

    private void OnGUI()
    {
        GUILayout.Space(10f);
        EditorGUILayout.LabelField("Scene3 Image DropBox", EditorStyles.boldLabel);
        EditorGUILayout.HelpBox(statusMessage, MessageType.Info);

        GUILayout.Space(8f);

        // Drag-and-Drop Zone
        Rect dropArea = GUILayoutUtility.GetRect(0f, 200f, GUILayout.ExpandWidth(true));
        GUI.Box(dropArea, previewTexture == null ? "\n\n\nDrop Room Image Here\n(.png / .jpg / .jpeg)" : string.Empty, EditorStyles.helpBox);

        if (previewTexture != null)
        {
            Rect innerRect = new Rect(dropArea.x + 8f, dropArea.y + 8f, dropArea.width - 16f, dropArea.height - 16f);
            GUI.DrawTexture(innerRect, previewTexture, ScaleMode.ScaleToFit);
        }

        HandleDragAndDrop(dropArea);

        GUILayout.Space(8f);

        // File Picker & Clear Row
        EditorGUILayout.BeginHorizontal();
        if (GUILayout.Button("Browse Image...", GUILayout.Height(26f)))
        {
            string selected = EditorUtility.OpenFilePanel("Select Room Image", "", "png,jpg,jpeg");
            if (!string.IsNullOrEmpty(selected))
            {
                AcceptImage(selected);
            }
        }

        GUI.enabled = !string.IsNullOrEmpty(droppedImagePath);
        if (GUILayout.Button("Clear", GUILayout.Width(70f), GUILayout.Height(26f)))
        {
            ClearSelection();
        }
        GUI.enabled = true;
        EditorGUILayout.EndHorizontal();

        if (!string.IsNullOrEmpty(droppedImagePath))
        {
            GUILayout.Space(4f);
            EditorGUILayout.LabelField("Selected File:", Path.GetFileName(droppedImagePath), EditorStyles.miniLabel);
        }

        GUILayout.FlexibleSpace();

        // Generate / Launch Button
        GUI.enabled = !string.IsNullOrEmpty(droppedImagePath) && File.Exists(droppedImagePath);
        if (GUILayout.Button("Generate 3D Scene (Enter Play Mode)", GUILayout.Height(36f)))
        {
            EditorPrefs.SetString(PREF_IMAGE_PATH, droppedImagePath);
            EditorPrefs.SetBool(PREF_LAUNCHED_FROM_DROPBOX, true);

            if (!EditorApplication.isPlaying)
            {
                EditorApplication.isPlaying = true;
            }
        }
        GUI.enabled = true;

        GUILayout.Space(10f);
    }

    private void HandleDragAndDrop(Rect dropArea)
    {
        Event evt = Event.current;
        if (!dropArea.Contains(evt.mousePosition))
        {
            return;
        }

        if (evt.type == EventType.DragUpdated || evt.type == EventType.DragPerform)
        {
            bool validFile = false;
            if (DragAndDrop.paths != null && DragAndDrop.paths.Length > 0)
            {
                string ext = Path.GetExtension(DragAndDrop.paths[0]).ToLowerInvariant();
                validFile = (ext == ".png" || ext == ".jpg" || ext == ".jpeg");
            }

            DragAndDrop.visualMode = validFile ? DragAndDropVisualMode.Copy : DragAndDropVisualMode.Rejected;

            if (evt.type == EventType.DragPerform && validFile)
            {
                DragAndDrop.AcceptDrag();
                AcceptImage(DragAndDrop.paths[0]);
            }

            evt.Use();
        }
    }

    private void AcceptImage(string path)
    {
        droppedImagePath = path;
        EditorPrefs.SetString(PREF_IMAGE_PATH, droppedImagePath);
        LoadPreviewTexture(droppedImagePath);
        statusMessage = $"Ready: {Path.GetFileName(droppedImagePath)}";
        Repaint();
    }

    private void LoadPreviewTexture(string path)
    {
        if (previewTexture != null)
        {
            DestroyImmediate(previewTexture);
        }

        byte[] bytes = File.ReadAllBytes(path);
        previewTexture = new Texture2D(2, 2);
        previewTexture.LoadImage(bytes);
    }

    private void ClearSelection()
    {
        droppedImagePath = string.Empty;
        EditorPrefs.DeleteKey(PREF_IMAGE_PATH);
        EditorPrefs.SetBool(PREF_LAUNCHED_FROM_DROPBOX, false);
        if (previewTexture != null)
        {
            DestroyImmediate(previewTexture);
            previewTexture = null;
        }
        statusMessage = "Drag & drop a .png or .jpg room image into the box below.";
        Repaint();
    }
}