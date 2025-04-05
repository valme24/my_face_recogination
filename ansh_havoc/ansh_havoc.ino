

int pin = 13;
void setup() {
  // put your setup code here, to run once:
pinMode(pin,OUTPUT);
Serial.begin(9600);
}

void loop() {
  // put your main code here, to run repeatedly:
  if(Serial.available()==HIGH){
    char i = Serial.read();
    if(i=='a'){
      digitalWrite(pin,HIGH);
      delay(2000);

    }
    else{
      Serial.print("serial is not found");

    }
  digitalWrite(pin,LOW); 


   
  }
  

}
