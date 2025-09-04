"""Document processing and text extraction pipeline."""

import os
import mimetypes
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import hashlib
import tempfile
import subprocess
import io

# Text processing
import re
from loguru import logger

# Document processing libraries
try:
    import fitz  # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False
    logger.warning("PyMuPDF not available - PDF processing will be limited")

try:
    from docx import Document as DocxDocument
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False
    logger.warning("python-docx not available - Word document processing disabled")

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    logger.warning("pandas not available - Excel/CSV processing disabled")

try:
    from PIL import Image
    import pytesseract
    HAS_OCR = True
except ImportError:
    HAS_OCR = False
    logger.warning("PIL/pytesseract not available - image OCR disabled")

from backend.config import settings
from backend.models import Document, Chunk

class DocumentProcessor:
    """Handles document ingestion and text extraction."""
    
    def __init__(self):
        self.supported_types = {
            'text/plain': self._extract_text,
        }
        
        # Add supported types based on available libraries
        if HAS_PYMUPDF:
            self.supported_types['application/pdf'] = self._extract_pdf
        if HAS_DOCX:
            self.supported_types['application/vnd.openxmlformats-officedocument.wordprocessingml.document'] = self._extract_docx
        if HAS_PANDAS:
            self.supported_types['application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'] = self._extract_xlsx
            self.supported_types['text/csv'] = self._extract_csv
        if HAS_OCR:
            self.supported_types['image/png'] = self._extract_image_ocr
            self.supported_types['image/jpeg'] = self._extract_image_ocr
            self.supported_types['image/jpg'] = self._extract_image_ocr
    
    def process_file(self, file_path: str, filename: str) -> Tuple[Document, List[str]]:
        """
        Process a file and extract text chunks.
        
        Returns:
            Tuple of (Document metadata, List of text chunks)
        """
        # Read file and calculate hash
        with open(file_path, 'rb') as f:
            file_content = f.read()
        
        file_hash = Document.calculate_sha256(file_content)
        mime_type, _ = mimetypes.guess_type(filename)
        
        if not mime_type or mime_type not in self.supported_types:
            raise ValueError(f"Unsupported file type: {mime_type}")
        
        # Create document metadata
        document = Document(
            path=file_path,
            filename=filename,
            sha256=file_hash,
            mime_type=mime_type,
            file_size=len(file_content)
        )
        
        # Extract text using appropriate method
        extractor = self.supported_types[mime_type]
        text_chunks = extractor(file_path, file_content)
        
        # Set title if not already set
        if not document.title:
            document.title = Path(filename).stem
        
        logger.info(f"Processed {filename}: {len(text_chunks)} chunks extracted")
        return document, text_chunks
    
    def _extract_pdf(self, file_path: str, file_content: bytes) -> List[Dict[str, Any]]:
        """Extract text from PDF, with OCR fallback for scanned documents."""
        chunks = []
        
        try:
            # Try direct text extraction first
            doc = fitz.open(file_path)
            
            for page_num in range(doc.page_count):
                page = doc.page(page_num)
                text = page.get_text()
                
                # If page has little text, try OCR
                if len(text.strip()) < 50:
                    text = self._ocr_pdf_page(file_path, page_num)
                
                if text.strip():
                    chunks.extend(self._chunk_text(text, page_num + 1))
            
            doc.close()
            
        except Exception as e:
            logger.warning(f"Direct PDF extraction failed, trying OCR: {e}")
            # Fallback to full OCR
            chunks = self._ocr_pdf_full(file_path)
        
        return chunks
    
    def _ocr_pdf_page(self, file_path: str, page_num: int) -> str:
        """OCR a specific PDF page."""
        try:
            doc = fitz.open(file_path)
            page = doc.page(page_num)
            pix = page.get_pixmap(dpi=settings.OCR_DPI)
            img_data = pix.tobytes("png")
            
            # Convert to PIL Image and OCR
            image = Image.open(io.BytesIO(img_data))
            text = pytesseract.image_to_string(image, lang=settings.OCR_LANGUAGE)
            
            doc.close()
            return text
            
        except Exception as e:
            logger.error(f"OCR failed for page {page_num}: {e}")
            return ""
    
    def _ocr_pdf_full(self, file_path: str) -> List[Dict[str, Any]]:
        """OCR entire PDF using ocrmypdf."""
        chunks = []
        
        try:
            with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as temp_file:
                # Use ocrmypdf for better OCR results
                subprocess.run([
                    'ocrmypdf',
                    '--language', settings.OCR_LANGUAGE,
                    '--deskew',
                    '--clean',
                    file_path,
                    temp_file.name
                ], check=True, capture_output=True)
                
                # Extract text from OCR'd PDF
                doc = fitz.open(temp_file.name)
                for page_num in range(doc.page_count):
                    page = doc.page(page_num)
                    text = page.get_text()
                    if text.strip():
                        chunks.extend(self._chunk_text(text, page_num + 1))
                
                doc.close()
                os.unlink(temp_file.name)
                
        except subprocess.CalledProcessError:
            logger.warning("ocrmypdf not available, using pytesseract fallback")
            # Fallback to pytesseract
            chunks = self._ocr_with_pytesseract(file_path)
        
        return chunks
    
    def _ocr_with_pytesseract(self, file_path: str) -> List[Dict[str, Any]]:
        """OCR PDF using pytesseract as fallback."""
        chunks = []
        
        try:
            doc = fitz.open(file_path)
            for page_num in range(doc.page_count):
                page = doc.page(page_num)
                pix = page.get_pixmap(dpi=settings.OCR_DPI)
                img_data = pix.tobytes("png")
                
                image = Image.open(io.BytesIO(img_data))
                text = pytesseract.image_to_string(image, lang=settings.OCR_LANGUAGE)
                
                if text.strip():
                    chunks.extend(self._chunk_text(text, page_num + 1))
            
            doc.close()
            
        except Exception as e:
            logger.error(f"Pytesseract OCR failed: {e}")
        
        return chunks
    
    def _extract_docx(self, file_path: str, file_content: bytes) -> List[Dict[str, Any]]:
        """Extract text from Word document."""
        chunks = []
        
        try:
            doc = DocxDocument(file_path)
            text_parts = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_parts.append(paragraph.text)
            
            # Also extract from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        text_parts.append(" | ".join(row_text))
            
            full_text = "\n".join(text_parts)
            chunks = self._chunk_text(full_text)
            
        except Exception as e:
            logger.error(f"DOCX extraction failed: {e}")
        
        return chunks
    
    def _extract_xlsx(self, file_path: str, file_content: bytes) -> List[Dict[str, Any]]:
        """Extract text from Excel file."""
        chunks = []
        
        try:
            # Read all sheets
            excel_file = pd.ExcelFile(file_path)
            
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                
                # Convert DataFrame to text
                text_parts = [f"Sheet: {sheet_name}"]
                
                # Add column headers
                if not df.empty:
                    headers = " | ".join(str(col) for col in df.columns)
                    text_parts.append(f"Headers: {headers}")
                    
                    # Add rows (limit to prevent huge chunks)
                    for idx, row in df.head(100).iterrows():
                        row_text = " | ".join(str(val) for val in row.values if pd.notna(val))
                        if row_text.strip():
                            text_parts.append(row_text)
                
                sheet_text = "\n".join(text_parts)
                chunks.extend(self._chunk_text(sheet_text))
        
        except Exception as e:
            logger.error(f"XLSX extraction failed: {e}")
        
        return chunks
    
    def _extract_csv(self, file_path: str, file_content: bytes) -> List[Dict[str, Any]]:
        """Extract text from CSV file."""
        chunks = []
        
        try:
            df = pd.read_csv(file_path)
            
            text_parts = []
            
            # Add column headers
            if not df.empty:
                headers = " | ".join(str(col) for col in df.columns)
                text_parts.append(f"Headers: {headers}")
                
                # Add rows (limit to prevent huge chunks)
                for idx, row in df.head(200).iterrows():
                    row_text = " | ".join(str(val) for val in row.values if pd.notna(val))
                    if row_text.strip():
                        text_parts.append(row_text)
            
            full_text = "\n".join(text_parts)
            chunks = self._chunk_text(full_text)
        
        except Exception as e:
            logger.error(f"CSV extraction failed: {e}")
        
        return chunks
    
    def _extract_text(self, file_path: str, file_content: bytes) -> List[Dict[str, Any]]:
        """Extract text from plain text file."""
        chunks = []
        
        try:
            # Try different encodings
            for encoding in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    text = file_content.decode(encoding)
                    chunks = self._chunk_text(text)
                    break
                except UnicodeDecodeError:
                    continue
        
        except Exception as e:
            logger.error(f"Text extraction failed: {e}")
        
        return chunks
    
    def _extract_image_ocr(self, file_path: str, file_content: bytes) -> List[Dict[str, Any]]:
        """Extract text from image using OCR."""
        chunks = []
        
        try:
            image = Image.open(file_path)
            text = pytesseract.image_to_string(image, lang=settings.OCR_LANGUAGE)
            
            if text.strip():
                chunks = self._chunk_text(text)
        
        except Exception as e:
            logger.error(f"Image OCR failed: {e}")
        
        return chunks
    
    def _chunk_text(self, text: str, page_number: Optional[int] = None) -> List[Dict[str, Any]]:
        """Split text into chunks with overlap."""
        # Clean text
        text = re.sub(r'\s+', ' ', text).strip()
        
        if not text:
            return []
        
        chunks = []
        chunk_size = settings.CHUNK_SIZE
        overlap = settings.CHUNK_OVERLAP
        
        # Simple sentence-aware chunking
        sentences = re.split(r'[.!?]+', text)
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # Check if adding this sentence would exceed chunk size
            if len(current_chunk) + len(sentence) > chunk_size and current_chunk:
                chunks.append({
                    'text': current_chunk.strip(),
                    'page_number': page_number
                })
                
                # Start new chunk with overlap
                words = current_chunk.split()
                if len(words) > overlap:
                    current_chunk = " ".join(words[-overlap:]) + " " + sentence
                else:
                    current_chunk = sentence
            else:
                current_chunk += " " + sentence if current_chunk else sentence
        
        # Add final chunk
        if current_chunk.strip():
            chunks.append({
                'text': current_chunk.strip(),
                'page_number': page_number
            })
        
        return chunks
