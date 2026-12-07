/**
 * LeafGuard — Client-Side JavaScript
 * Handles drag-and-drop, image preview, client-side validation,
 * spinner state on submit, and interactive confirmations.
 */

document.addEventListener('DOMContentLoaded', () => {
    // ----------------------------------------------------
    // Upload form elements
    // ----------------------------------------------------
    const uploadForm = document.getElementById('upload-form');
    const dropZone = document.getElementById('drop-zone');
    const fileGallery = document.getElementById('file-gallery');
    const fileCamera = document.getElementById('file-camera');
    const previewContainer = document.getElementById('preview-container');
    const imagePreview = document.getElementById('image-preview');
    const clearPreviewBtn = document.getElementById('clear-preview');
    const fileNameDisplay = document.getElementById('file-name-display');
    const fileError = document.getElementById('file-error');
    const fileErrorText = document.getElementById('file-error-text');
    const submitBtn = document.getElementById('submit-btn');
    const submitText = document.getElementById('submit-text');
    const submitSpinner = document.getElementById('submit-spinner');

    const MAX_FILE_SIZE = 8 * 1024 * 1024; // 8 MB
    const ALLOWED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];

    // Track the currently active file (from drop or input)
    let activeFile = null;

    function showError(message) {
        if (fileError && fileErrorText) {
            fileErrorText.textContent = message;
            fileError.classList.remove('d-none');
        }
    }

    function clearError() {
        if (fileError && fileErrorText) {
            fileErrorText.textContent = '';
            fileError.classList.add('d-none');
        }
    }

    function formatFileSize(bytes) {
        if (bytes < 1024) return bytes + ' B';
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
        return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
    }

    function validateFile(file) {
        if (!file) {
            showError('Please choose a leaf photo.');
            return false;
        }

        const isValidType = ALLOWED_TYPES.includes(file.type) ||
            /\.(jpe?g|png|webp)$/i.test(file.name);

        if (!isValidType) {
            showError('Invalid file format. Please upload a JPG, PNG, or WebP image.');
            return false;
        }

        if (file.size > MAX_FILE_SIZE) {
            showError('File is too large (' + formatFileSize(file.size) + '). Maximum allowed size is 8 MB.');
            return false;
        }

        clearError();
        return true;
    }

    function handleSelectedFile(file) {
        if (!validateFile(file)) {
            clearSelectedFile();
            return;
        }

        activeFile = file;

        // Display preview using FileReader
        const reader = new FileReader();
        reader.onload = (e) => {
            if (imagePreview) {
                imagePreview.src = e.target.result;
            }
            if (previewContainer) {
                previewContainer.classList.remove('d-none');
            }
            if (fileNameDisplay) {
                fileNameDisplay.textContent = file.name + ' (' + formatFileSize(file.size) + ')';
            }
            if (submitBtn) {
                submitBtn.removeAttribute('disabled');
            }
        };
        reader.onerror = () => {
            showError('Failed to read image file. Please try selecting again.');
            clearSelectedFile();
        };
        reader.readAsDataURL(file);
    }

    function clearSelectedFile() {
        activeFile = null;
        if (fileGallery) fileGallery.value = '';
        if (fileCamera) fileCamera.value = '';
        if (imagePreview) imagePreview.src = '';
        if (previewContainer) previewContainer.classList.add('d-none');
        if (fileNameDisplay) fileNameDisplay.textContent = '';
        if (submitBtn) submitBtn.setAttribute('disabled', 'true');
    }

    // ----------------------------------------------------
    // File inputs (Gallery & Camera)
    // ----------------------------------------------------
    if (fileGallery) {
        fileGallery.addEventListener('change', (e) => {
            if (e.target.files && e.target.files[0]) {
                handleSelectedFile(e.target.files[0]);
            }
        });
    }

    if (fileCamera) {
        fileCamera.addEventListener('change', (e) => {
            if (e.target.files && e.target.files[0]) {
                handleSelectedFile(e.target.files[0]);
            }
        });
    }

    if (clearPreviewBtn) {
        clearPreviewBtn.addEventListener('click', () => {
            clearSelectedFile();
            clearError();
        });
    }

    // ----------------------------------------------------
    // Drag and Drop Zone
    // ----------------------------------------------------
    if (dropZone) {
        ['dragenter', 'dragover'].forEach((eventName) => {
            dropZone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropZone.classList.add('drop-zone--active');
            });
        });

        ['dragleave', 'drop'].forEach((eventName) => {
            dropZone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropZone.classList.remove('drop-zone--active');
            });
        });

        dropZone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            if (dt && dt.files && dt.files[0]) {
                const droppedFile = dt.files[0];
                handleSelectedFile(droppedFile);

                // Assign to fileGallery input via DataTransfer if supported
                if (fileGallery && window.DataTransfer) {
                    try {
                        const dataTransfer = new DataTransfer();
                        dataTransfer.items.add(droppedFile);
                        fileGallery.files = dataTransfer.files;
                    } catch (err) {
                        console.warn('Could not update input files via DataTransfer:', err);
                    }
                }
            }
        });

        // Keyboard accessibility (Enter/Space opens file picker)
        dropZone.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                if (fileGallery) fileGallery.click();
            }
        });
    }

    // ----------------------------------------------------
    // Form Submit & Spinner state
    // ----------------------------------------------------
    if (uploadForm) {
        uploadForm.addEventListener('submit', (e) => {
            const fileInput = (fileGallery && fileGallery.files && fileGallery.files[0]) ||
                              (fileCamera && fileCamera.files && fileCamera.files[0]) ||
                              activeFile;

            if (!fileInput) {
                e.preventDefault();
                showError('Please choose or take a photo of a crop leaf before analyzing.');
                return;
            }

            if (!validateFile(fileInput)) {
                e.preventDefault();
                return;
            }

            // If activeFile was set via drag-and-drop and input has no files, attach via FormData
            if (activeFile && fileGallery && (!fileGallery.files || fileGallery.files.length === 0)) {
                // If DataTransfer was not supported, submit via standard form fetch or populate input
                if (window.DataTransfer) {
                    try {
                        const dt = new DataTransfer();
                        dt.items.add(activeFile);
                        fileGallery.files = dt.files;
                    } catch (err) {
                        // Let form proceed
                    }
                }
            }

            // Show loading state
            if (submitBtn) {
                submitBtn.setAttribute('disabled', 'true');
            }
            if (submitText) {
                submitText.classList.add('d-none');
            }
            if (submitSpinner) {
                submitSpinner.classList.remove('d-none');
            }
        });
    }

    // ----------------------------------------------------
    // Clear History confirmation
    // ----------------------------------------------------
    const clearHistoryForm = document.getElementById('clear-history-form');
    if (clearHistoryForm) {
        clearHistoryForm.addEventListener('submit', (e) => {
            const confirmed = window.confirm(
                'Are you sure you want to clear all prediction history? This action cannot be undone.'
            );
            if (!confirmed) {
                e.preventDefault();
            }
        });
    }
});

